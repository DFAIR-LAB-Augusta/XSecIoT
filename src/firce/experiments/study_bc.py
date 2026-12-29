"""Study B (explanation latency and stability) and Study C (template and LLM reports) for issue #181."""

from __future__ import annotations

import gc
import json
import statistics
import time

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from firce.novelty.evaluation import (
    evaluate_explanation_faithfulness,
    evaluate_explanation_utility,
    evaluate_noise_faithfulness,
)
from firce.novelty.explain import explain_with_lime, explain_with_shap
from firce.novelty.report_scoring import (
    CORRECT,
    INCORRECT,
    NOT_CLAIMED,
    UNSUPPORTED,
    FlowTruth,
    extract_claims,
    score_claims,
    score_consistency,
    score_naming,
)
from firce.novelty.template_report import generate_template_report
from firce.utils.config import ModelVariant

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    import pandas as pd

    from firce.novelty.llm_reporting import LocalLLMBackend
    from firce.runtime.sim_types import SimulationRuntime

_TREE_VARIANTS = (ModelVariant.DT, ModelVariant.RF, ModelVariant.XGB)
_BACKGROUND_ROWS = 50
_FAITHFULNESS_K = 5
_UTILITY_KEYS = (
    'latency_mean_seconds',
    'latency_p50_seconds',
    'latency_p95_seconds',
    'latency_max_seconds',
    'attribution_consistency_overall',
    'attribution_consistency_by_class',
)


def select_flows_to_explain(flags: np.ndarray, n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Pick up to n_samples known (unflagged) and n_samples unknown (flagged) stream row positions.

    Both groups are seeded samples without replacement from one generator; an empty pool gives an empty group.

    Returns:
        The sorted known row positions and the sorted unknown row positions.
    """
    flags = np.asarray(flags, dtype=bool)
    rng = np.random.default_rng(seed)
    groups = []
    for pool in (np.flatnonzero(~flags), np.flatnonzero(flags)):
        groups.append(np.sort(rng.choice(pool, size=min(n_samples, pool.size), replace=False)))
    return groups[0], groups[1]


def _seeded_shap(
    model: Any, background: np.ndarray, x: np.ndarray, names: list[str], model_type: str, seed: int
) -> dict[str, Any]:
    """Run explain_with_shap; the kernel path samples from the global RNG, so seed it and restore the state."""
    if model_type == 'tree':
        return explain_with_shap(model, background, x, names, model_type=model_type)
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        return explain_with_shap(model, background, x, names, model_type=model_type)
    finally:
        np.random.set_state(state)


def explain_stream(
    runtime: SimulationRuntime,
    stream_features: np.ndarray,
    flags: np.ndarray,
    feature_names: Sequence[str],
    n_samples: int,
    seed: int,
    explainers: Sequence[str] = ('shap',),
) -> dict[str, Any]:
    """
    Explain up to n_samples known and n_samples unknown stream flows per explainer, timing each explanation.

    SHAP uses the tree path for dt/rf/xgb and the kernel path otherwise, mirroring `_explain_model_type`. LIME
    uses the stream as training data and returns contributions keyed by every feature name. Latency covers the
    explainer call only.

    Args:
        runtime: Runtime whose monitor model is explained.
        stream_features: Monitor feature matrix of the stream, row-aligned with `flags`.
        flags: Boolean novelty flags for the stream.
        feature_names: Name of each feature column.
        n_samples: Maximum number of flows explained per group.
        seed: Seed for the flow samples, the background, the SHAP kernel and LIME.
        explainers: Any of 'shap' and 'lime'.

    Returns:
        {'baseline': column-wise background median, 'explainers': {name: {'known'|'unknown':
        {'explanations', 'latencies', 'rows'}}}}.
    """
    model = runtime.monitor.model
    names = list(feature_names)
    model_type = 'tree' if runtime.config.model_variant in _TREE_VARIANTS else 'kernel'
    known_rows, unknown_rows = select_flows_to_explain(flags, n_samples, seed)

    background = stream_features
    if len(background) > _BACKGROUND_ROWS:
        picked = np.random.default_rng(seed).choice(len(background), size=_BACKGROUND_ROWS, replace=False)
        background = background[picked]
    class_names = [str(c) for c in model.classes_]

    def explain(name: str, x: np.ndarray) -> dict[str, Any]:
        if name == 'shap':
            return _seeded_shap(model, background, x, names, model_type, seed)
        return explain_with_lime(model, stream_features, x, names, class_names, feature_keys=True, random_state=seed)

    result: dict[str, Any] = {}
    for name in explainers:
        groups: dict[str, Any] = {}
        for group, rows in (('known', known_rows), ('unknown', unknown_rows)):
            explanations: list[dict[str, Any]] = []
            latencies: list[float] = []
            for row in rows:
                start = time.perf_counter()
                explanations.append(explain(name, stream_features[row]))
                latencies.append(time.perf_counter() - start)
            groups[group] = {'explanations': explanations, 'latencies': latencies, 'rows': rows}
        result[name] = groups
    return {'baseline': np.median(background, axis=0), 'explainers': result}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def summarize_across_seeds(per_seed: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Cross-seed Study B summary: each seed's `summarize_groups` output to mean, std, min and max per metric.

    Every numeric scalar metric of each explainer and group becomes `{mean, std, min, max, n}` over the seeds
    holding a non-null value; std is None with fewer than two seeds. Non-numeric entries (by-class mappings) are skipped.
    """
    out: dict[str, Any] = {}
    for seed_summary in per_seed:
        for explainer, groups in seed_summary.items():
            for group, metrics in groups.items():
                target = out.setdefault(explainer, {}).setdefault(group, {})
                for metric, value in metrics.items():
                    if _is_number(value):
                        target.setdefault(metric, []).append(float(value))
    return {
        explainer: {
            group: {
                metric: {
                    'mean': statistics.fmean(values),
                    'std': statistics.stdev(values) if len(values) > 1 else None,
                    'min': min(values),
                    'max': max(values),
                    'n': len(values),
                }
                for metric, values in metrics.items()
            }
            for group, metrics in groups.items()
        }
        for explainer, groups in out.items()
    }


def summarize_groups(
    model: Any,
    stream_features: np.ndarray,
    feature_names: Sequence[str],
    explained: dict[str, Any],
    noise_scales: Sequence[float] = (),
    noise_seed: int = 0,
    noise_reference_features: np.ndarray | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """
    Summarise each explainer's known and unknown group (output of `explain_stream`).

    Each group gets latency and consistency metrics, faithfulness metrics and n_explained; an empty group
    gets None values and an empty by-class mapping. Faithfulness uses k = min(5, n_features // 2), recorded as
    faithfulness_k.

    With `noise_scales`, each group also gets noise_faithfulness_<s>_{fraction,mean_diff,n} per scale s
    (sigma = s x the per-feature std of the reference, clipped to its [min, max]), noise_reference and
    noise_reference_n. The reference is `noise_reference_features` (noise_reference = 'train') when given,
    else `stream_features` (noise_reference = 'stream').
    """
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    top_k = min(_FAITHFULNESS_K, len(feature_names) // 2)
    noise_source = 'stream' if noise_reference_features is None else 'train'
    reference = np.asarray(
        stream_features if noise_reference_features is None else noise_reference_features, dtype=float
    )
    for name, groups in explained['explainers'].items():
        summary[name] = {}
        for group, data in groups.items():
            explanations = data['explanations']
            if explanations:
                metrics = evaluate_explanation_utility(explanations, data['latencies'])
            else:
                metrics = dict.fromkeys(_UTILITY_KEYS)
                metrics['attribution_consistency_by_class'] = {}
            metrics.update(
                evaluate_explanation_faithfulness(
                    model,
                    stream_features[data['rows']],
                    explanations,
                    list(feature_names),
                    explained['baseline'],
                    top_k,
                )
            )
            metrics['faithfulness_k'] = top_k
            if noise_scales:
                noise = evaluate_noise_faithfulness(
                    model,
                    stream_features[data['rows']],
                    explanations,
                    list(feature_names),
                    reference.std(axis=0),
                    reference.min(axis=0),
                    reference.max(axis=0),
                    top_k,
                    noise_scales,
                    noise_seed,
                )
                for scale, block in noise.items():
                    metrics.update({f'noise_faithfulness_{scale:g}_{key}': value for key, value in block.items()})
                metrics['noise_reference'] = noise_source
                metrics['noise_reference_n'] = len(reference)
            metrics['n_explained'] = len(explanations)
            summary[name][group] = metrics
    return summary


def run_study_c(
    explanations: Sequence[dict[str, Any]],
    contexts: Sequence[dict[str, float]],
    llm_backend: LocalLLMBackend | None = None,
) -> list[dict[str, Any]]:
    """
    Build a template report per explanation and, with a backend, an LLM report too.

    Args:
        explanations: Outputs of `explain_with_shap`.
        contexts: Novelty context (`max_softmax`, `tau`, `alpha`) per explanation.
        llm_backend: Optional local LLM backend.

    Returns:
        One dict per explanation with `template_report` and `llm_report` (None without a backend).
    """
    records = []
    for explanation, context in zip(explanations, contexts, strict=True):
        start = time.perf_counter()
        template_report = generate_template_report(explanation, context)
        template_report['cost'] = {
            'time_s': time.perf_counter() - start,
            'prompt_tokens': None,
            'generated_tokens': None,
            'gpu_peak_bytes': None,
        }
        records.append({
            'predicted_class': explanation['predicted_class'],
            'template_report': template_report,
            'llm_report': llm_backend.report(explanation, context) if llm_backend is not None else None,
        })
    return records


def match_attempt_span(
    gt_windows: pd.DataFrame | None, session_id: Any, device: Any, timestamp: float
) -> tuple[float, float] | None:
    """
    Return (start_unix, end_unix) of the GT attempt of this session and device whose window holds `timestamp`.

    The window is strict, [start_unix, end_unix] with no lookback. None when there are no attack logs or no
    attempt matches.
    """
    if gt_windows is None or session_id is None:
        return None
    hit = gt_windows[
        (gt_windows['tag'].astype(str) == str(session_id))
        & (gt_windows['device'].astype(str) == str(device))
        & (gt_windows['start_unix'] <= timestamp)
        & (timestamp <= gt_windows['end_unix'])
    ]
    if hit.empty:
        return None
    first = hit.iloc[0]
    return float(first['start_unix']), float(first['end_unix'])


def score_study_c_records(
    records: Sequence[dict[str, Any]],
    rows: Sequence[int],
    stream: Any,
    gt_windows: pd.DataFrame | None,
    class_vocab: Iterable[str],
    held_out: Iterable[str],
) -> list[dict[str, Any]]:
    """
    Score each Study C record's template report and every LLM arm's report against its flow's truth.

    Args:
        records: Outputs of `run_study_c`, one per explained stream row; `llm_reports` ({arm: report}) is optional.
        rows: Stream row index of each record.
        stream: Scored stream (`y_true`, `device`, `timestamp` and optional `session_id`).
        gt_windows: GT attempts (tag, device, start_unix, end_unix), or None without attack logs.
        class_vocab: Class names a report may name (model classes; held-out classes are added).
        held_out: Held-out class names.

    Returns:
        One dict per record: `scores` ({'template', 'llm'}; llm is {arm: scores}, or None without LLM arms),
        `attempt_span`, `naming` ({'template', 'llm'}: True/False/None per report, see `score_naming`) and
        `claims` ({arm: Claims}, or None without LLM arms; the input to the consistency score).
    """
    held_out = list(held_out)
    classes = [*class_vocab, *held_out]
    devices = [str(d) for d in dict.fromkeys(stream.device)]
    out = []
    for i, record in zip(rows, records, strict=True):
        device = str(stream.device[i])
        session = None if stream.session_id is None else stream.session_id[i]
        span = match_attempt_span(gt_windows, session, device, float(stream.timestamp[i]))
        truth = FlowTruth(
            true_label=str(stream.y_true[i]), device=device, attempt_span=span, gt_available=gt_windows is not None
        )
        scores: dict[str, Any] = {
            'template': score_claims(
                extract_claims(record['template_report']['raw_output'], classes, devices), truth, held_out
            )
        }
        arm_reports = record.get('llm_reports')
        llm_claims = (
            {arm: extract_claims(report['raw_output'], classes, devices) for arm, report in arm_reports.items()}
            if arm_reports
            else None
        )
        scores['llm'] = (
            {arm: score_claims(claims, truth, held_out) for arm, claims in llm_claims.items()} if llm_claims else None
        )
        naming = {
            'template': score_naming(record['template_report'], truth['true_label'], classes),
            'llm': {arm: score_naming(report, truth['true_label'], classes) for arm, report in arm_reports.items()}
            if arm_reports
            else None,
        }
        out.append({'scores': scores, 'attempt_span': span, 'naming': naming, 'claims': llm_claims})
    return out


def _tally(statuses: Iterable[str | None]) -> dict[str, int] | None:
    counts = dict.fromkeys((CORRECT, INCORRECT, UNSUPPORTED, NOT_CLAIMED), 0)
    for status in statuses:
        if status is None:
            return None
        counts[status] += 1
    return counts


def _accuracy(values: list[bool | None]) -> float | None:
    scored = [v for v in values if v is not None]
    return float(np.mean(scored)) if scored else None


def _kind_stats(parts: list[tuple[dict[str, Any], tuple[float, float] | None]]) -> dict[str, Any]:
    return {
        'n_rows': len(parts),
        'n_attempt_matched': sum(span is not None for _, span in parts),
        'cls': _tally(score['cls'] for score, _ in parts),
        'device': _tally(score['device'] for score, _ in parts),
        'timing': _tally(score['timing'] for score, _ in parts),
        'novelty_call_accuracy': _accuracy([score['novelty_call_correct'] for score, _ in parts]),
        'nearest_class_accuracy': _accuracy([score['nearest_class_correct'] for score, _ in parts]),
    }


COST_FIELDS = ('time_s', 'prompt_tokens', 'generated_tokens', 'gpu_peak_bytes')


def _cost_summary(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per cost field: n, mean, std, min and max over the reports that recorded it (older rows have no cost)."""
    summary: dict[str, Any] = {}
    for field in COST_FIELDS:
        values = [r['cost'][field] for r in reports if r.get('cost') is not None and r['cost'].get(field) is not None]
        summary[field] = {
            'n': len(values),
            'mean': float(np.mean(values)) if values else None,
            'std': float(np.std(values, ddof=1)) if len(values) > 1 else None,
            'min': min(values) if values else None,
            'max': max(values) if values else None,
        }
    return summary


def arm_name(model: str, strategy: str) -> str:
    """Name the arm of a manifest model and prompt strategy; `arm_model` inverts it."""
    return f'{model}:{strategy}'


def arm_model(arm: str) -> str:
    """Return the manifest model name of an arm named by `arm_name`."""
    return arm.split(':', 1)[0]


def build_llm_arms(models: Sequence[str], strategies: Sequence[str]) -> list[dict[str, Any]]:
    """One arm per manifest model and prompt strategy, named by `arm_name` and carrying the pinned checkpoint."""
    from firce.novelty.llm_models import get_model

    arms = []
    for name in models:
        entry = get_model(name)
        arms.extend(
            {
                'arm': arm_name(name, strategy),
                'model': name,
                'hub_id': entry.hub_id,
                'revision': entry.revision,
                'dtype': entry.dtype,
                'strategy': strategy,
            }
            for strategy in strategies
        )
    return arms


def _model_consistency(scored: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    """Per model, the mean over records of `score_consistency` across that model's strategies (arm '<model>:<strategy>')."""
    by_model: dict[str, list[float | None]] = {}
    for s in scored:
        per_model: dict[str, list[Any]] = {}
        for arm, claims in (s.get('claims') or {}).items():
            per_model.setdefault(arm_model(arm), []).append(claims)
        for model, group in per_model.items():
            by_model.setdefault(model, []).append(score_consistency(group))
    return {model: _mean_or_none(values) for model, values in by_model.items()}


def _mean_or_none(values: list[float | None]) -> float | None:
    used = [v for v in values if v is not None]
    return float(np.mean(used)) if used else None


def summarize_study_c(
    scored: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """
    Summarise scored Study C rows: the template, and each LLM arm.

    The template and every arm get n_rows, n_attempt_matched, per-field counts of
    correct/incorrect/unsupported/not_claimed (timing None when not scored) and the mean of novelty_call_correct
    and nearest_class_correct over the rows where they are not None. `llm` is {arm: those stats plus n_parsed and
    paths ({path: count}), both from `records`' `llm_reports` when given}, or None without LLM arms. With `records`,
    the template and each arm also get `cost`: per field of COST_FIELDS, n, mean, std, min and max.
    The template and each arm get `naming_rate` (mean of `naming` over reports that name something, None if none do);
    the summary adds `consistency` ({model: mean agreement across its strategies}, None without LLM arms).
    """
    template = [(s['scores']['template'], s['attempt_span']) for s in scored]
    naming = [s['naming'] for s in scored if 'naming' in s]
    arms = list(dict.fromkeys(arm for s in scored for arm in (s['scores']['llm'] or {})))
    llm: dict[str, Any] | None = None
    if arms:
        llm = {}
        for arm in arms:
            parts = [(s['scores']['llm'][arm], s['attempt_span']) for s in scored if arm in (s['scores']['llm'] or {})]
            llm[arm] = _kind_stats(parts)
            llm[arm]['naming_rate'] = _accuracy([n['llm'][arm] for n in naming if arm in (n['llm'] or {})])
            if records is not None:
                reports = [r['llm_reports'][arm] for r in records if arm in (r.get('llm_reports') or {})]
                llm[arm]['n_parsed'] = sum(bool(report.get('parsed', True)) for report in reports)
                llm[arm]['paths'] = dict(Counter(report.get('path', 'n/a') for report in reports))
                llm[arm]['cost'] = _cost_summary(reports)
    template_stats = _kind_stats(template)
    template_stats['naming_rate'] = _accuracy([n['template'] for n in naming])
    if records is not None:
        template_stats['cost'] = _cost_summary([r['template_report'] for r in records])
    return {'template': template_stats, 'llm': llm, 'consistency': _model_consistency(scored) if llm else None}


def _arm_file(seed_dir: Path, arm: dict[str, Any]) -> Path:
    return seed_dir / 'study_c_llm' / f'{arm["model"]}__{arm["strategy"]}.jsonl'


def _free_gpu_memory() -> None:
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_llm_arms(
    explanations: Sequence[dict[str, Any]],
    contexts: Sequence[dict[str, float]],
    known_classes: list[str],
    arms: Sequence[dict[str, Any]],
    seed_dir: Path,
    load_backend: Callable[[str], Any],
) -> dict[str, list[dict[str, Any]]]:
    """
    Generate claim reports for every arm, one resident model at a time, resuming from finished arm files.

    Each arm's reports go to `seed_dir/study_c_llm/<model>__<strategy>.jsonl` as soon as the arm finishes. An arm
    whose file exists is skipped, and a model with no pending arm is not loaded. The model is released before the
    next one loads.

    Args:
        explanations: Flagged-flow explanations with `predicted_class` set.
        contexts: Novelty context per explanation.
        known_classes: The model's class names (never the held-out names).
        arms: Dicts with `arm`, `model` and `strategy`.
        seed_dir: The seed's results directory.
        load_backend: Maps a manifest model name to a loaded backend.

    Returns:
        {arm: one report per explanation} for every arm whose file is present, in `arms` order.
    """
    from firce.novelty.llm_claims import generate_claim_report

    for model in dict.fromkeys(a['model'] for a in arms):
        pending = [a for a in arms if a['model'] == model and not _arm_file(seed_dir, a).exists()]
        if not pending:
            continue
        backend = load_backend(model)
        for arm in pending:
            reports = [
                generate_claim_report(backend, explanation, context, known_classes, arm['strategy'])
                for explanation, context in zip(explanations, contexts, strict=True)
            ]
            path = _arm_file(seed_dir, arm)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps({'report': report}) + '\n' for report in reports))
            tmp.replace(path)
        del backend
        _free_gpu_memory()
    done: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        path = _arm_file(seed_dir, arm)
        if path.exists():
            done[arm['arm']] = [json.loads(line)['report'] for line in path.read_text().splitlines()]
    return done
