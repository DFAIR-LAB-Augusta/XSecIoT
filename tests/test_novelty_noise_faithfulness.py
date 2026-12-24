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


def test_noise_faithfulness_empty_input_gives_none():
    result = _run(np.empty((0, 10)), [])
    for block in result.values():
        assert block == {'fraction': None, 'mean_diff': None, 'n': 0}
