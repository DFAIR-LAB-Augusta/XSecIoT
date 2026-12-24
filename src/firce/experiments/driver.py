"""Direction 3 experiment driver: Study A over seeds, with optional Studies B and C (issue #181)."""

from __future__ import annotations

import dataclasses
import json
import logging
import resource
import subprocess

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from firce.experiments.scoring import build_runtime, score_frame
from firce.experiments.split import split_device_time_blocks
from firce.experiments.study_a import build_scores_frame, evaluate_seed_sessions, make_run_id, write_results
from firce.experiments.study_bc import (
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
    from firce.runtime.sim_types import SimulationRuntime

logger = logging.getLogger(__name__)

BC_RULE = 'combined'
BC_TARGET = 0.05
NOISE_REFERENCE_MAX_ROWS = 5000
BC_FA_MODE = 'per_class'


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


def build_llm_arms(models: Sequence[str], strategies: Sequence[str]) -> list[dict[str, Any]]:
    """One arm per manifest model and prompt strategy, named '<model>:<strategy>' and carrying the pinned checkpoint."""
    from firce.novelty.llm_models import get_model

    arms = []
    for name in models:
        entry = get_model(name)
        arms.extend(
            {
                'arm': f'{name}:{strategy}',
                'model': name,
                'hub_id': entry.hub_id,
                'revision': entry.revision,
                'dtype': entry.dtype,
                'strategy': strategy,
            }
            for strategy in strategies
        )
    return arms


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


def _study_bc(
    runtime: SimulationRuntime,
    stream: Any,
    flags: np.ndarray,
    row: dict[str, Any],
    class_names: Sequence[str],
    seed_dir: Path,
    seed: int,
    *,
    train: pd.DataFrame,
    preset: DatasetPreset,
    study_b: bool,
    study_c: bool,
    n_samples: int,
    study_b_explainer: str,
    noise_scales: Sequence[float],
    llm_backend: Any,
    llm_backend_type: str | None,
    llm_arms: Sequence[dict[str, Any]],
    llm_loader: Callable[[str], Any],
    gt_windows: pd.DataFrame | None,
    held_out: Sequence[str],
) -> None:
    names = _feature_names(runtime, stream.features.shape[1])
    selected = ('shap', 'lime') if study_b_explainer == 'both' else (study_b_explainer,)
    computed = (*selected, 'shap') if study_c and 'shap' not in selected else selected
    explained = explain_stream(runtime, stream.features, flags, names, n_samples, seed, computed)
    by_code = {str(c): name for c, name in zip(runtime.monitor.model.classes_, class_names, strict=True)}
    for groups in explained['explainers'].values():
        for group in groups.values():
            for explanation in group['explanations']:
                explanation['predicted_class'] = by_code[str(explanation['predicted_class'])]
    if study_b:
        train_features = _train_noise_reference(runtime, train, preset, seed)
        summary = summarize_groups(
            runtime.monitor.model, stream.features, names, explained, noise_scales, seed, train_features
        )
        _dump_json(seed_dir / 'study_b.json', {e: summary[e] for e in selected})
    if study_c:
        unknown = explained['explainers']['shap']['unknown']
        explanations, rows = unknown['explanations'], unknown['rows']
        max_softmax = np.max(stream.probas, axis=1)
        contexts = [
            {'max_softmax': float(max_softmax[i]), 'tau': float(row['tau']), 'alpha': float(row['alpha'])} for i in rows
        ]
        reports = run_study_c(explanations, contexts, llm_backend)
        if llm_backend is not None:
            for report in reports:
                report['llm_reports'] = {llm_backend_type: report['llm_report']}
        if llm_arms:
            arm_reports = run_llm_arms(explanations, contexts, class_names, llm_arms, seed_dir, llm_loader)
            for i, report in enumerate(reports):
                report.setdefault('llm_reports', {}).update({arm: done[i] for arm, done in arm_reports.items()})
        scored = score_study_c_records(reports, rows, stream, gt_windows, class_names, held_out)
        lines = [
            json.dumps({'row_index': int(i), **report, 'scores': s['scores']}, default=_json_default)
            for i, report, s in zip(rows, reports, scored, strict=True)
        ]
        _dump_json(seed_dir / 'study_c_summary.json', summarize_study_c(scored, reports))
        (seed_dir / 'study_c.jsonl').write_text('\n'.join(lines) + ('\n' if lines else ''))


def run_experiment(
    preset: DatasetPreset,
    seeds: Sequence[int],
    out_root: Path,
    *,
    held_out: Sequence[str] | None = None,
    model_variant: str = 'rf',
    ce_type: str = 'ice',
    use_mlp: bool = False,
    study_b: bool = False,
    study_c: bool = False,
    study_b_samples: int = 50,
    study_b_explainer: str = 'shap',
    study_b_noise_scales: Sequence[float] = (0.05, 0.1, 0.25),
    llm_backend_type: str | None = None,
    llm_model_path: str | None = None,
    llm_models: Sequence[str] = (),
    llm_strategies: Sequence[str] = ('zero_shot',),
    run_id: str | None = None,
    llm_loader: Callable[[str], Any] = load_manifest_backend,
) -> Path:
    """
    Run Study A over `seeds` (plus Studies B and C when requested) and write the results directory.

    Args:
        preset: Dataset preset (path, columns, default held-out classes).
        seeds: One split-and-model seed per run.
        out_root: Root directory; results go to `out_root/<preset.name>/<run id>/`.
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

    Returns:
        The run directory.

    Raises:
        ValueError: `llm_backend_type` and `llm_models` are both set (the legacy backend would stay on the GPU
            beside each manifest model), or `out_root` is inside the protected data root.
    """
    if llm_backend_type is not None and llm_models:
        raise ValueError(
            'llm_backend_type and llm_models cannot be combined: use the legacy backend or manifest models'
        )
    if held_out is not None:
        preset = dataclasses.replace(preset, held_out=tuple(held_out))
    if preset.protected_root is not None:
        protected = preset.protected_root(preset).resolve()
        if out_root.resolve().is_relative_to(protected):
            raise ValueError(f'out_root {out_root} is inside the protected data root {protected}')
    run_dir = out_root / preset.name / (run_id or make_run_id())
    run_dir.mkdir(parents=True, exist_ok=True)

    llm_backend = None
    if study_c and llm_backend_type is not None:
        from firce.novelty.llm_reporting import create_local_llm_backend

        llm_backend = create_local_llm_backend(llm_backend_type, model_name_or_path=llm_model_path)

    llm_arms = build_llm_arms(llm_models, llm_strategies) if study_c else []
    if study_c and llm_backend_type is not None:
        llm_arms_config = [
            {
                'arm': llm_backend_type,
                'model': llm_model_path,
                'hub_id': None,
                'revision': None,
                'dtype': None,
                'strategy': None,
            }
        ]
    else:
        llm_arms_config = []
    llm_arms_config += llm_arms

    data = preset.loader(preset) if preset.loader is not None else pd.read_csv(preset.resolved_path)
    per_seed: dict[int, list[dict[str, Any]]] = {}
    scores: dict[int, pd.DataFrame] = {}
    per_session: dict[int, list[dict[str, Any]]] = {}
    val_strategies: dict[int, str] = {}
    change_point_sources: dict[int, str] = {}
    fa_excluded: dict[str, dict[str, list[str]]] = {}
    for seed in seeds:
        split = (
            preset.splitter(data, preset, seed)
            if preset.splitter is not None
            else split_device_time_blocks(data, preset, seed)
        )
        val_strategies[seed] = split.val_strategy
        change_point_sources[seed] = 'first_flow' if split.gt_windows is None else 'gt_log'
        seed_dir = run_dir / f'seed_{seed}'
        runtime = build_runtime(
            split.train.drop(columns='provenance', errors='ignore'),
            preset,
            seed_dir / 'work',
            seed,
            model_variant,
            ce_type,
            use_mlp,
        )
        val = score_frame(runtime, split.val, preset)
        stream = score_frame(runtime, split.stream, preset)
        names = class_names_of(runtime)
        change_points = getattr(data, 'change_points', None)
        rows, per_session[seed] = evaluate_seed_sessions(
            val,
            stream,
            preset.held_out,
            names,
            gt_windows=split.gt_windows,
            change_points=change_points if change_points is not None and len(change_points) else None,
            session_days=getattr(data, 'session_days', None),
        )
        per_seed[seed] = rows
        fa_excluded[str(seed)] = {
            str(r['target_fa']): r['fa_excluded_classes']
            for r in rows
            if r['rule'] == BC_RULE and r['fa_mode'] == BC_FA_MODE
        }
        scores[seed] = build_scores_frame(stream, rows)
        if study_b or study_c:
            row = next(
                r for r in rows if r['rule'] == BC_RULE and r['target_fa'] == BC_TARGET and r['fa_mode'] == BC_FA_MODE
            )
            flags = scores[seed][f'flag_{BC_RULE}_{BC_TARGET}_{BC_FA_MODE}'].to_numpy(dtype=bool)
            seed_dir.mkdir(parents=True, exist_ok=True)
            _study_bc(
                runtime,
                stream,
                flags,
                row,
                names,
                seed_dir,
                seed,
                train=split.train,
                preset=preset,
                study_b=study_b,
                study_c=study_c,
                n_samples=study_b_samples,
                study_b_explainer=study_b_explainer,
                noise_scales=study_b_noise_scales,
                llm_backend=llm_backend,
                llm_backend_type=llm_backend_type,
                llm_arms=llm_arms,
                llm_loader=llm_loader,
                gt_windows=split.gt_windows,
                held_out=preset.held_out,
            )

    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    logger.info('peak RSS %d kB', peak_rss_kb)
    config = {
        'preset': preset.name,
        'data_path': str(preset.resolved_path),
        'seeds': list(seeds),
        'held_out': list(preset.held_out),
        'model_variant': model_variant,
        'ce_type': ce_type,
        'use_mlp': use_mlp,
        'study_b': study_b,
        'study_b_samples': study_b_samples,
        'study_b_explainer': study_b_explainer,
        'study_b_noise_scales': list(study_b_noise_scales),
        'study_c': study_c,
        'llm_backend_type': llm_backend_type,
        'llm_model_path': llm_model_path,
        'git_sha': _git_sha(),
        'val_strategy': {str(seed): strategy for seed, strategy in val_strategies.items()},
        'change_point_source': {str(seed): source for seed, source in change_point_sources.items()},
        'fa_modes': list(FA_MODES),
        'fa_excluded_classes': fa_excluded,
        'peak_rss_kb': peak_rss_kb,
    }
    if llm_arms_config:
        config['llm_arms'] = llm_arms_config
    if preset.describe is not None:
        config.update(preset.describe(data))
    write_results(run_dir, config, per_seed, scores, per_session)
    if study_b:
        seed_summaries = [json.loads((run_dir / f'seed_{seed}' / 'study_b.json').read_text()) for seed in seeds]
        _dump_json(run_dir / 'study_b_summary.json', summarize_across_seeds(seed_summaries))
    return run_dir
