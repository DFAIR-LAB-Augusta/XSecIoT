"""Tests for the Study B known/unknown explanation groups."""

from types import SimpleNamespace

import numpy as np
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from firce.experiments.study_bc import explain_stream, select_flows_to_explain, summarize_groups
from firce.utils.config import ModelVariant

SUMMARY_KEYS = {
    'latency_mean_seconds',
    'latency_p50_seconds',
    'latency_p95_seconds',
    'latency_max_seconds',
    'attribution_consistency_overall',
    'attribution_consistency_by_class',
    'faithfulness_mean_diff',
    'faithfulness_fraction',
    'faithfulness_n_ties',
    'faithfulness_n',
    'faithfulness_k',
    'n_explained',
}


def _data(n_features=12, n=60):
    rng = np.random.default_rng(0)
    X = rng.random((n, n_features))
    y = (X[:, 0] + X[:, 1] > 1).astype(int)
    return X, y, [f'f{i}' for i in range(n_features)]


def _runtime(model, variant):
    return SimpleNamespace(
        monitor=SimpleNamespace(model=model),
        config=SimpleNamespace(model_variant=variant),
    )


def _flags(n=60):
    flags = np.zeros(n, dtype=bool)
    flags[::4] = True
    return flags


def test_select_known_unknown_disjoint_and_reproducible():
    flags = _flags()
    known, unknown = select_flows_to_explain(flags, 5, 3)
    assert len(known) == 5
    assert len(unknown) == 5
    assert not flags[known].any()
    assert flags[unknown].all()
    again = select_flows_to_explain(flags, 5, 3)
    assert np.array_equal(known, again[0])
    assert np.array_equal(unknown, again[1])


def test_select_without_flags_has_empty_unknown():
    known, unknown = select_flows_to_explain(np.zeros(20, dtype=bool), 4, 0)
    assert len(known) == 4
    assert len(unknown) == 0


@pytest.mark.parametrize(
    ['model', 'variant'],
    [
        [DecisionTreeClassifier(max_depth=4, random_state=0), ModelVariant.DT],
        [LogisticRegression(max_iter=200), ModelVariant.FEEDFORWARD],
    ],
)
@pytest.mark.parametrize('explainer', ['shap', 'lime'])
def test_explainers_key_contributions_by_every_feature(model, variant, explainer):
    X, y, names = _data()
    model.fit(X, y)
    explained = explain_stream(_runtime(model, variant), X, _flags(), names, 2, 0, [explainer])
    groups = explained['explainers'][explainer]
    for group in ('known', 'unknown'):
        assert len(groups[group]['explanations']) == 2
        for explanation in groups[group]['explanations']:
            assert set(explanation['contributions']) == set(names)
    summary = summarize_groups(model, X, names, explained)
    for group in ('known', 'unknown'):
        assert set(summary[explainer][group]) == SUMMARY_KEYS
        assert summary[explainer][group]['n_explained'] == 2
        assert summary[explainer][group]['faithfulness_k'] == 5


def test_empty_group_summary():
    X, y, names = _data()
    model = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    explained = explain_stream(_runtime(model, ModelVariant.DT), X, np.zeros(60, dtype=bool), names, 2, 0)
    empty = summarize_groups(model, X, names, explained)['shap']['unknown']
    assert set(empty) == SUMMARY_KEYS
    assert empty['n_explained'] == 0
    assert empty['faithfulness_n'] == 0
    assert empty['attribution_consistency_by_class'] == {}
    for key in ('latency_mean_seconds', 'latency_p95_seconds', 'attribution_consistency_overall'):
        assert empty[key] is None
    assert empty['faithfulness_mean_diff'] is None
    assert empty['faithfulness_fraction'] is None


def test_kernel_shap_is_seeded():
    X, y, names = _data()
    model = LogisticRegression(max_iter=200).fit(X, y)
    runtime = _runtime(model, ModelVariant.FEEDFORWARD)
    first = explain_stream(runtime, X, _flags(), names, 2, 7)
    second = explain_stream(runtime, X, _flags(), names, 2, 7)
    for group in ('known', 'unknown'):
        a = first['explainers']['shap'][group]['explanations']
        b = second['explainers']['shap'][group]['explanations']
        assert [e['contributions'] for e in a] == [e['contributions'] for e in b]


def test_faithfulness_k_clamps_for_few_features():
    X, y, names = _data(n_features=6)
    model = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    explained = explain_stream(_runtime(model, ModelVariant.DT), X, _flags(), names, 2, 0)
    summary = summarize_groups(model, X, names, explained)['shap']
    assert summary['known']['faithfulness_k'] == 3
    assert summary['unknown']['faithfulness_n'] == 2
