"""Direction 3 experiment driver: Study A over seeds, with optional Studies B and C (issue #181)."""

from __future__ import annotations

import dataclasses
import json
import logging
import resource
import subprocess

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from firce.experiments.presets import LoadedDataset
from firce.experiments.scoring import build_runtime, score_frame
from firce.experiments.split import split_device_time_blocks
from firce.experiments.study_a import (
    build_scores_frame,
    evaluate_seed_sessions,
    flag_column,
    make_run_id,
    write_results,
)
from firce.experiments.study_bc import (
    build_llm_arms,
    explain_stream,
    run_llm_arms,
    run_study_c,
    score_study_c_records,
    summarize_across_seeds,
    summarize_groups,
    summarize_study_c,
)
from firce.novelty.thresholds import FA_MODES

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from firce.experiments.presets import DatasetPreset
    from firce.experiments.split import SplitResult
    from firce.runtime.sim_types import SimulationRuntime

logger = logging.getLogger(__name__)

BC_RULE = 'combined'
BC_TARGET = 0.05
NOISE_REFERENCE_MAX_ROWS = 5000
BC_FA_MODE = 'per_class'
CONFIG_EXCLUDED_OPTIONS = ('llm_loader',)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _dump_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default))


def _git_sha() -> str:
    try:
        return subprocess.run(
            ['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 'nogit'


def class_names_of(runtime: SimulationRuntime) -> list[str]:
    """Class name of each probability column, decoding integer-encoded `classes_` via the label encoder."""
    classes = np.asarray(runtime.monitor.model.classes_)
    if runtime.label_encoder is not None and classes.dtype.kind in 'iu':
        classes = runtime.label_encoder.inverse_transform(classes)
    return [str(c) for c in classes]


def _feature_names(runtime: SimulationRuntime, n_features: int) -> list[str]:
    names = getattr(runtime.scaler, 'feature_names_in_', None)
    if names is not None and len(names) == n_features:
        return [str(n) for n in names]
    return [f'f{i}' for i in range(n_features)]


def load_manifest_backend(name: str) -> Any:
    """Load a manifest model from its local directory at its pinned revision and dtype."""
    from firce.novelty.llm_models import get_model
    from firce.novelty.llm_reporting import TransformersLocalBackend

    entry = get_model(name)
    return TransformersLocalBackend.from_pretrained(
        str(entry.local_dir), revision=entry.revision or None, dtype=entry.dtype
    )


def _train_noise_reference(
    runtime: SimulationRuntime, train: pd.DataFrame, preset: DatasetPreset, seed: int
) -> np.ndarray:
    """Monitor features of at most NOISE_REFERENCE_MAX_ROWS train rows (seeded sample when larger)."""
    sample = train.drop(columns='provenance', errors='ignore')
    if len(sample) > NOISE_REFERENCE_MAX_ROWS:
        sample = sample.sample(n=NOISE_REFERENCE_MAX_ROWS, random_state=seed)
    return score_frame(runtime, sample, preset).features


@dataclass(frozen=True)
class ExperimentOptions:
    """
    Knobs of one experiment run (everything but the preset, seeds and output root).

    Attributes:
        held_out: Held-out class names overriding `preset.held_out`.
        model_variant: Classifier variant name.
        ce_type: Conformal evaluator type name.
        use_mlp: Use the multiclass MLP as the conformal monitor model.
        study_b: Also explain flagged flows and write `seed_<k>/study_b.json`.
        study_c: Also write template reports to `seed_<k>/study_c.jsonl`.
        study_b_samples: Maximum flows explained per seed.
        study_b_explainer: Explainers written to `study_b.json`: 'shap', 'lime' or 'both'.
        study_b_noise_scales: Noise scales s (sigma = s x feature std) of the Study B noise-perturbation faithfulness.
        llm_backend_type: Local LLM backend type for Study C reports.
        llm_model_path: Model name or path for that backend.
        llm_models: Manifest model names; each runs every strategy in `llm_strategies` as one Study C arm.
        llm_strategies: Prompt strategies, 'zero_shot', 'few_shot' or 'cot'.
        run_id: Reuse `out_root/<preset.name>/<run_id>` instead of a fresh run id; finished LLM arms are skipped.
        llm_loader: Maps a manifest model name to a backend (replaceable in tests).
    """

    held_out: Sequence[str] | None = None
    model_variant: str = 'rf'
    ce_type: str = 'ice'
    use_mlp: bool = False
    study_b: bool = False
    study_c: bool = False
    study_b_samples: int = 50
    study_b_explainer: str = 'shap'
    study_b_noise_scales: Sequence[float] = (0.05, 0.1, 0.25)
    llm_backend_type: str | None = None
    llm_model_path: str | None = None
    llm_models: Sequence[str] = ()
    llm_strategies: Sequence[str] = ('zero_shot',)
    run_id: str | None = None
    llm_loader: Callable[[str], Any] = load_manifest_backend


@dataclass(frozen=True)
class _RunContext:
    preset: DatasetPreset
    data: LoadedDataset
    run_dir: Path
    llm_backend: Any
    llm_arms: Sequence[dict[str, Any]]


@dataclass(frozen=True)
class _SeedContext:
    run: _RunContext
    runtime: SimulationRuntime
    stream: Any
    flags: np.ndarray
    row: dict[str, Any]
    class_names: Sequence[str]
    seed_dir: Path
    seed: int
    split: SplitResult


@dataclass(frozen=True)
class _SeedResult:
    rows: list[dict[str, Any]]
    sessions: list[dict[str, Any]]
    scores: pd.DataFrame
    val_strategy: str
    change_point_source: str
    fa_excluded: dict[str, list[str]]


def _explain(context: _SeedContext, options: ExperimentOptions) -> tuple[dict[str, Any], tuple[str, ...], list[str]]:
    runtime, stream = context.runtime, context.stream
    names = _feature_names(runtime, stream.features.shape[1])
    selected = ('shap', 'lime') if options.study_b_explainer == 'both' else (options.study_b_explainer,)
    computed = (*selected, 'shap') if options.study_c and 'shap' not in selected else selected
    explained = explain_stream(
        runtime, stream.features, context.flags, names, options.study_b_samples, context.seed, computed
    )
    by_code = {str(c): name for c, name in zip(runtime.monitor.model.classes_, context.class_names, strict=True)}
    for groups in explained['explainers'].values():
        for group in groups.values():
            for explanation in group['explanations']:
                explanation['predicted_class'] = by_code[str(explanation['predicted_class'])]
    return explained, selected, names


def _write_study_b(
    context: _SeedContext,
    options: ExperimentOptions,
    explained: dict[str, Any],
    selected: tuple[str, ...],
    names: list[str],
) -> None:
    runtime, stream = context.runtime, context.stream
    train_features = _train_noise_reference(runtime, context.split.train, context.run.preset, context.seed)
    summary = summarize_groups(
        runtime.monitor.model, stream.features, names, explained, options.study_b_noise_scales, context.seed,
        train_features,
    )  # fmt: skip
    _dump_json(context.seed_dir / 'study_b.json', {e: summary[e] for e in selected})


def _write_study_c(context: _SeedContext, options: ExperimentOptions, explained: dict[str, Any]) -> None:
    run, stream, row = context.run, context.stream, context.row
    unknown = explained['explainers']['shap']['unknown']
    explanations, rows = unknown['explanations'], unknown['rows']
    max_softmax = np.max(stream.probas, axis=1)
    contexts = [
        {'max_softmax': float(max_softmax[i]), 'tau': float(row['tau']), 'alpha': float(row['alpha'])} for i in rows
    ]
    reports = run_study_c(explanations, contexts, run.llm_backend)
    if run.llm_backend is not None:
        for report in reports:
            report['llm_reports'] = {options.llm_backend_type: report['llm_report']}
    if run.llm_arms:
        arm_reports = run_llm_arms(
            explanations, contexts, context.class_names, run.llm_arms, context.seed_dir, options.llm_loader
        )
        for i, report in enumerate(reports):
            report.setdefault('llm_reports', {}).update({arm: done[i] for arm, done in arm_reports.items()})
    held_out = run.preset.held_out
    scored = score_study_c_records(reports, rows, stream, context.split.gt_windows, context.class_names, held_out)
    lines = [
        json.dumps({'row_index': int(i), **report, 'scores': s['scores']}, default=_json_default)
        for i, report, s in zip(rows, reports, scored, strict=True)
    ]
    _dump_json(context.seed_dir / 'study_c_summary.json', summarize_study_c(scored, reports))
    (context.seed_dir / 'study_c.jsonl').write_text('\n'.join(lines) + ('\n' if lines else ''))


def _study_bc(context: _SeedContext, options: ExperimentOptions) -> None:
    explained, selected, names = _explain(context, options)
    if options.study_b:
        _write_study_b(context, options, explained, selected, names)
    if options.study_c:
        _write_study_c(context, options, explained)


def _run_seed(run: _RunContext, seed: int, options: ExperimentOptions) -> _SeedResult:
    preset, data = run.preset, run.data
    split = (
        preset.splitter(data.data, preset, seed)
        if preset.splitter is not None
        else split_device_time_blocks(data.data, preset, seed)
    )
    seed_dir = run.run_dir / f'seed_{seed}'
    train = split.train.drop(columns='provenance', errors='ignore')
    runtime = build_runtime(
        train, preset, seed_dir / 'work', seed, options.model_variant, options.ce_type, options.use_mlp
    )
    val = score_frame(runtime, split.val, preset)
    stream = score_frame(runtime, split.stream, preset)
    names = class_names_of(runtime)
    change_points = data.change_points
    rows, sessions = evaluate_seed_sessions(
        val,
        stream,
        preset.held_out,
        names,
        gt_windows=split.gt_windows,
        change_points=change_points if change_points is not None and len(change_points) else None,
        session_days=data.session_days,
    )
    scores = build_scores_frame(stream, rows)
    fa_excluded = {
        str(r['target_fa']): r['fa_excluded_classes']
        for r in rows
        if r['rule'] == BC_RULE and r['fa_mode'] == BC_FA_MODE
    }
    if options.study_b or options.study_c:
        row = next(
            r for r in rows if r['rule'] == BC_RULE and r['target_fa'] == BC_TARGET and r['fa_mode'] == BC_FA_MODE
        )
        flags = scores[flag_column(BC_RULE, BC_TARGET, BC_FA_MODE)].to_numpy(dtype=bool)
        seed_dir.mkdir(parents=True, exist_ok=True)
        _study_bc(_SeedContext(run, runtime, stream, flags, row, names, seed_dir, seed, split), options)
    source = 'first_flow' if split.gt_windows is None else 'gt_log'
    return _SeedResult(rows, sessions, scores, split.val_strategy, source, fa_excluded)


def _resolve_preset(preset: DatasetPreset, out_root: Path, options: ExperimentOptions) -> DatasetPreset:
    if options.llm_backend_type is not None and options.llm_models:
        raise ValueError(
            'llm_backend_type and llm_models cannot be combined: use the legacy backend or manifest models'
        )
    if options.held_out is not None:
        preset = dataclasses.replace(preset, held_out=tuple(options.held_out))
    if preset.protected_root is not None:
        protected = preset.protected_root(preset).resolve()
        if out_root.resolve().is_relative_to(protected):
            raise ValueError(f'out_root {out_root} is inside the protected data root {protected}')
    return preset


def _llm_arms_config(options: ExperimentOptions, llm_arms: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    config: list[dict[str, Any]] = []
    if options.study_c and options.llm_backend_type is not None:
        config.append({
            'arm': options.llm_backend_type,
            'model': options.llm_model_path,
            'hub_id': None,
            'revision': None,
            'dtype': None,
            'strategy': None,
        })
    return config + list(llm_arms)


def _build_config(
    context: _RunContext, seeds: Sequence[int], options: ExperimentOptions, results: dict[int, _SeedResult]
) -> dict[str, Any]:
    preset = context.preset
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    logger.info('peak RSS %d kB', peak_rss_kb)
    chosen = {k: v for k, v in dataclasses.asdict(options).items() if k not in CONFIG_EXCLUDED_OPTIONS}
    config = {
        'preset': preset.name,
        'data_path': str(preset.resolved_path),
        'seeds': list(seeds),
        **chosen,
        'held_out': list(preset.held_out),
        'git_sha': _git_sha(),
        'val_strategy': {str(seed): r.val_strategy for seed, r in results.items()},
        'change_point_source': {str(seed): r.change_point_source for seed, r in results.items()},
        'fa_modes': list(FA_MODES),
        'fa_excluded_classes': {str(seed): r.fa_excluded for seed, r in results.items()},
        'peak_rss_kb': peak_rss_kb,
    }
    arms_config = _llm_arms_config(options, context.llm_arms)
    if arms_config:
        config['llm_arms'] = arms_config
    if preset.describe is not None:
        config.update(preset.describe(context.data.data))
    return config


def run_experiment(preset: DatasetPreset, seeds: Sequence[int], out_root: Path, options: ExperimentOptions) -> Path:
    """
    Run Study A over `seeds` (plus Studies B and C when requested) and write the results directory.

    Args:
        preset: Dataset preset (path, columns, default held-out classes).
        seeds: One split-and-model seed per run.
        out_root: Root directory; results go to `out_root/<preset.name>/<run id>/`.
        options: Model, Study B, Study C and LLM knobs (see `ExperimentOptions`).

    Returns:
        The run directory.

    Raises:
        ValueError: `llm_backend_type` and `llm_models` are both set (the legacy backend would stay on the GPU
            beside each manifest model), or `out_root` is inside the protected data root.
    """
    preset = _resolve_preset(preset, out_root, options)
    run_dir = out_root / preset.name / (options.run_id or make_run_id())
    run_dir.mkdir(parents=True, exist_ok=True)
    llm_backend = None
    if options.study_c and options.llm_backend_type is not None:
        from firce.novelty.llm_reporting import create_local_llm_backend

        llm_backend = create_local_llm_backend(options.llm_backend_type, model_name_or_path=options.llm_model_path)
    llm_arms = build_llm_arms(options.llm_models, options.llm_strategies) if options.study_c else []
    data = preset.loader(preset) if preset.loader is not None else LoadedDataset(data=pd.read_csv(preset.resolved_path))
    context = _RunContext(preset, data, run_dir, llm_backend, llm_arms)
    results = {seed: _run_seed(context, seed, options) for seed in seeds}
    write_results(
        run_dir,
        _build_config(context, seeds, options, results),
        {seed: r.rows for seed, r in results.items()},
        {seed: r.scores for seed, r in results.items()},
        {seed: r.sessions for seed, r in results.items()},
    )
    if options.study_b:
        seed_summaries = [json.loads((run_dir / f'seed_{seed}' / 'study_b.json').read_text()) for seed in seeds]
        _dump_json(run_dir / 'study_b_summary.json', summarize_across_seeds(seed_summaries))
    return run_dir
