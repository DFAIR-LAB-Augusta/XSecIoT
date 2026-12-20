"""Study B (explanation latency and stability) and Study C (template and LLM reports) for issue #181."""

from __future__ import annotations

import time

from typing import TYPE_CHECKING, Any

import numpy as np

from firce.novelty.evaluation import evaluate_explanation_faithfulness, evaluate_explanation_utility
from firce.novelty.explain import explain_with_lime, explain_with_shap
from firce.novelty.template_report import generate_template_report
from firce.utils.config import ModelVariant

if TYPE_CHECKING:
    from collections.abc import Sequence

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


def summarize_groups(
    model: Any,
    stream_features: np.ndarray,
    feature_names: Sequence[str],
    explained: dict[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    """
    Summarise each explainer's known and unknown group (output of `explain_stream`).

    Each group gets latency and consistency metrics, faithfulness metrics and n_explained; an empty group
    gets None values and an empty by-class mapping. Faithfulness uses k = min(5, n_features // 2), recorded as
    faithfulness_k.
    """
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    top_k = min(_FAITHFULNESS_K, len(feature_names) // 2)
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
    from firce.novelty.llm_reporting import generate_report

    records = []
    for explanation, context in zip(explanations, contexts, strict=True):
        records.append({
            'predicted_class': explanation['predicted_class'],
            'template_report': generate_template_report(explanation, context),
            'llm_report': generate_report(llm_backend, explanation, context) if llm_backend is not None else None,
        })
    return records
