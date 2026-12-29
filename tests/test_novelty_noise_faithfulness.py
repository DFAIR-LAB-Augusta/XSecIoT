import numpy as np

from firce.novelty.evaluation import evaluate_noise_faithfulness


class _FirstFeatureModel:
    """Two-class model whose class-0 probability depends only on feature 0."""

    def predict_proba(self, x):
        p = 1.0 / (1.0 + np.exp(-np.asarray(x)[:, 0]))
        return np.column_stack([p, 1.0 - p])


NAMES = [f'f{i}' for i in range(10)]
STD = np.ones(10)
LOW = np.full(10, -50.0)
HIGH = np.full(10, 50.0)


def _rows(n=40):
    rows = np.random.default_rng(0).normal(size=(n, 10))
    rows[:, 0] = 1.0
    return rows


def _explanations(n, top_name='f0'):
    contributions = {name: 0.01 * (i + 1) for i, name in enumerate(NAMES)}
    contributions[top_name] = 10.0
    return [{'contributions': dict(contributions)} for _ in range(n)]


def _run(rows, explanations, scales=(0.05, 0.1, 0.25), seed=0):
    return evaluate_noise_faithfulness(_FirstFeatureModel(), rows, explanations, NAMES, STD, LOW, HIGH, 3, scales, seed)


def test_noise_faithfulness_is_deterministic_under_seed():
    rows = _rows()
    first = _run(rows, _explanations(len(rows)), seed=3)
    again = _run(rows, _explanations(len(rows)), seed=3)
    other = _run(rows, _explanations(len(rows)), seed=4)
    assert first == again
    assert first != other


def test_noise_faithfulness_prefers_the_attributed_feature():
    rows = _rows()
    right = _run(rows, _explanations(len(rows), 'f0'), scales=(1.0,))[1.0]
    wrong = _run(rows, _explanations(len(rows), 'f9'), scales=(1.0,))[1.0]
    assert right['mean_diff'] > wrong['mean_diff']
    assert right['fraction'] > 0.5


def test_noise_faithfulness_one_block_per_scale():
    rows = _rows(8)
    result = _run(rows, _explanations(8), scales=(0.05, 0.1, 0.25))
    assert list(result) == [0.05, 0.1, 0.25]
    for block in result.values():
        assert set(block) == {'fraction', 'mean_diff', 'n'}
        assert block['n'] == 8


def test_noise_faithfulness_clips_to_observed_range():
    rows = _rows(8)
    clipped = evaluate_noise_faithfulness(
        _FirstFeatureModel(), rows, _explanations(8), NAMES, STD * 100, rows.min(axis=0), rows.max(axis=0), 3, (1.0,), 0
    )
    assert 0.0 <= clipped[1.0]['fraction'] <= 1.0


class _LinearFirstFeatureModel:
    """Two-class model whose class-0 probability is linear in feature 0, so a clip shows up as a drop."""

    def predict_proba(self, x):
        p = 0.5 + np.asarray(x)[:, 0] / 1000.0
        return np.column_stack([p, 1.0 - p])


def test_noise_faithfulness_clipping_alone_is_not_a_perturbation():
    rows = _rows(8)
    rows[:, 0] = 60.0
    explanations = _explanations(8, 'f0')
    for scale in (0.0, 1e-6):
        result = evaluate_noise_faithfulness(
            _LinearFirstFeatureModel(), rows, explanations, NAMES, STD, LOW, HIGH, 3, (scale,), 0
        )[scale]
        assert abs(result['mean_diff']) < 1e-5
    zero = evaluate_noise_faithfulness(
        _LinearFirstFeatureModel(), rows, explanations, NAMES, STD, LOW, HIGH, 3, (0.0,), 0
    )[0.0]
    assert zero['mean_diff'] == 0.0
    assert zero['fraction'] == 0.0


class _GatedModel:
    """Class-0 probability follows feature 0 only while feature 1 is exactly 0, so a clip on feature 0 cannot cancel."""

    def predict_proba(self, x):
        x = np.asarray(x)
        p = 0.5 + np.where(x[:, 1] == 0.0, x[:, 0] / 1000.0, 0.0)
        return np.column_stack([p, 1.0 - p])


def test_noise_faithfulness_unperturbed_out_of_range_feature_is_untouched_in_both_sets():
    rows = _rows(8)
    rows[:, 0] = 60.0
    rows[:, 1] = 0.0
    contributions = {name: 1.0 for name in NAMES}
    contributions.update(f1=10.0, f3=9.0, f4=8.0, f2=0.001, f5=0.002, f6=0.003)
    explanations = [{'contributions': dict(contributions)} for _ in range(8)]
    result = evaluate_noise_faithfulness(_GatedModel(), rows, explanations, NAMES, STD, LOW, HIGH, 3, (1e-6,), 0)[1e-6]
    assert abs(result['mean_diff'] - 0.06) < 1e-9
    assert result['fraction'] == 1.0


def test_noise_faithfulness_zero_noise_leaves_out_of_range_columns_alone():
    rows = _rows(8)
    rows[:, 0] = 100.0
    result = _run(rows, _explanations(8, 'f9'), scales=(0.0,))[0.0]
    assert result['mean_diff'] == 0.0
    assert result['fraction'] == 0.0


def test_noise_faithfulness_empty_input_gives_none():
    result = _run(np.empty((0, 10)), [])
    for block in result.values():
        assert block == {'fraction': None, 'mean_diff': None, 'n': 0}


def _summarize(monkeypatch, stream, reference):
    from firce.experiments import study_bc

    seen = {}

    def fake(model, rows, explanations, names, std, low, high, top_k, scales, seed):
        seen.update(std=std, low=low, high=high)
        return {}

    monkeypatch.setattr(study_bc, 'evaluate_noise_faithfulness', fake)
    explained = {
        'baseline': None,
        'explainers': {'shap': {'known': {'explanations': [], 'latencies': [], 'rows': []}}},
    }
    summary = study_bc.summarize_groups(
        _FirstFeatureModel(), stream, NAMES, explained, (0.1,), 0, noise_reference_features=reference
    )
    return summary['shap']['known'], seen


def test_summarize_groups_scales_noise_by_the_given_reference(monkeypatch):
    stream = np.random.default_rng(1).normal(size=(30, 10))
    reference = 3.0 * np.random.default_rng(2).normal(size=(20, 10))
    metrics, seen = _summarize(monkeypatch, stream, reference)
    np.testing.assert_allclose(seen['std'], reference.std(axis=0))
    np.testing.assert_allclose(seen['low'], reference.min(axis=0))
    assert metrics['noise_reference'] == 'train'
    assert metrics['noise_reference_n'] == 20


def test_summarize_groups_falls_back_to_the_stream_reference(monkeypatch):
    stream = np.random.default_rng(1).normal(size=(30, 10))
    metrics, seen = _summarize(monkeypatch, stream, None)
    np.testing.assert_allclose(seen['std'], stream.std(axis=0))
    assert metrics['noise_reference'] == 'stream'
