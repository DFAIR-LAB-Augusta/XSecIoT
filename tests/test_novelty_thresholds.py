import numpy as np
import pytest

from firce.novelty.decision_rules import NOVELTY_RULES, apply_novelty_rule
from firce.novelty.thresholds import DEFAULT_FA_TARGETS, FA_MODES, _select_combined, select_thresholds

N_ROWS = 6000
N_CLASSES = 3


def _make_known_class_sample(rng, calibration_scores):
    """Synthetic known-class sample: Dirichlet-like probas and p-values from the calibration scores.

    The p-value for class c is the share of class-c calibration scores (1 - proba_c) at or above the
    row's score, a stand-in for compute_all_class_p_values that avoids fitting a model.
    """
    probas = rng.dirichlet(np.full(N_CLASSES, 0.4), size=N_ROWS)
    p_values = {}
    for c in range(N_CLASSES):
        ref = np.sort(calibration_scores[c])
        scores = 1.0 - probas[:, c]
        p_values[c] = (ref.shape[0] - np.searchsorted(ref, scores, side='left') + 1) / (ref.shape[0] + 1)
    return probas, p_values


@pytest.fixture(scope='module')
def known_class_splits():
    rng = np.random.default_rng(178)
    calibration_scores = {c: 1.0 - rng.beta(2.0 + c, 1.0, size=2000) for c in range(N_CLASSES)}
    return _make_known_class_sample(rng, calibration_scores), _make_known_class_sample(rng, calibration_scores)


@pytest.mark.parametrize(['rule'], [[rule] for rule in NOVELTY_RULES])
@pytest.mark.parametrize(['target'], [[target] for target in DEFAULT_FA_TARGETS])
def test_matched_false_alert_held_back_rate(known_class_splits, rule, target):
    (probas_val, p_val), (probas_test, p_test) = known_class_splits
    selected = select_thresholds(rule, probas_val, p_val, target)
    assert selected['achieved_fa'] <= target
    flags = apply_novelty_rule(rule, probas_test, p_test, selected['tau'], selected['alpha'])
    assert abs(float(np.mean(flags)) - target) <= 0.01


@pytest.mark.parametrize(['rule'], [[rule] for rule in NOVELTY_RULES])
def test_matched_false_alert_deterministic(known_class_splits, rule):
    (probas_val, p_val), _ = known_class_splits
    assert select_thresholds(rule, probas_val, p_val, 0.05) == select_thresholds(rule, probas_val, p_val, 0.05)


def test_matched_false_alert_unused_threshold_is_inert(known_class_splits):
    (probas_val, p_val), _ = known_class_splits
    assert select_thresholds('confidence', probas_val, p_val, 0.05)['alpha'] == 0.0
    assert select_thresholds('conformal', probas_val, p_val, 0.05)['tau'] == 1.0


def test_matched_false_alert_rejects_invalid_input(known_class_splits):
    (probas_val, p_val), _ = known_class_splits
    with pytest.raises(ValueError, match='bogus'):
        select_thresholds('bogus', probas_val, p_val, 0.05)
    for bad_target in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            select_thresholds('confidence', probas_val, p_val, bad_target)
    with pytest.raises(ValueError):
        select_thresholds('confidence', probas_val[:0], {c: v[:0] for c, v in p_val.items()}, 0.05)


def _combined_flags(confidence, max_p, tau, alpha):
    return (confidence < tau) & (max_p < alpha)


def _tied_signals(seed, tied_share):
    rng = np.random.default_rng(seed)
    confidence = np.round(rng.beta(5.0, 1.5, size=2500), 2)
    max_p = np.round(rng.uniform(size=2500) * (0.5 + 0.5 * confidence), 2)
    if tied_share:
        confidence[rng.uniform(size=2500) < tied_share] = 1.0
    return confidence, max_p


def test_combined_shared_quantile_false_alert_and_monotone():
    confidence, max_p = _tied_signals(7, 0.0)
    picks = [_select_combined(confidence, max_p, target) for target in DEFAULT_FA_TARGETS]
    previous = None
    for target, (tau, alpha) in zip(DEFAULT_FA_TARGETS, picks):
        flags = _combined_flags(confidence, max_p, tau, alpha)
        assert float(np.mean(flags)) <= target
        if previous is not None:
            assert tau >= previous[0]
            assert alpha >= previous[1]
            assert not np.any(previous[2] & ~flags)
        previous = (tau, alpha, flags)


def test_combined_shared_quantile_deterministic():
    confidence, max_p = _tied_signals(7, 0.0)
    assert _select_combined(confidence, max_p, 0.05) == _select_combined(confidence, max_p, 0.05)


@pytest.mark.parametrize(['target'], [[target] for target in DEFAULT_FA_TARGETS])
def test_combined_shared_quantile_heavy_ties(target):
    confidence, max_p = _tied_signals(11, 0.9)
    tau, alpha = _select_combined(confidence, max_p, target)
    assert float(np.mean(_combined_flags(confidence, max_p, tau, alpha))) <= target


def test_combined_shared_quantile_select_thresholds_monotone(known_class_splits):
    (probas_val, p_val), _ = known_class_splits
    selected = [select_thresholds('combined', probas_val, p_val, target) for target in DEFAULT_FA_TARGETS]
    for target, row in zip(DEFAULT_FA_TARGETS, selected):
        assert row['achieved_fa'] <= target
    for smaller, larger in zip(selected, selected[1:]):
        assert smaller['tau'] <= larger['tau']
        assert smaller['alpha'] <= larger['alpha']


@pytest.mark.parametrize(['rule'], [['margin'], ['entropy']])
@pytest.mark.parametrize(['target'], [[target] for target in DEFAULT_FA_TARGETS])
def test_margin_entropy_thresholds_inert_alpha_and_ties(rule, target):
    rng = np.random.default_rng(7)
    probas = np.round(rng.dirichlet(np.full(N_CLASSES, 0.4), size=N_ROWS), 1)
    probas = probas / probas.sum(axis=1, keepdims=True).clip(min=1e-9)
    probas[::3] = [0.5, 0.5, 0.0]
    probas[1::3] = [1.0, 0.0, 0.0]
    p_values = {c: rng.uniform(size=N_ROWS) for c in range(N_CLASSES)}
    selected = select_thresholds(rule, probas, p_values, target)
    assert selected['alpha'] == 0.0
    assert selected['achieved_fa'] <= target
    flags = apply_novelty_rule(rule, probas, p_values, selected['tau'], selected['alpha'])
    assert float(np.mean(flags)) == selected['achieved_fa']


def _class_labeled_sample(seed, class_sizes, tied):
    """Validation rows whose class mix is skewed; `tied` rounds signals so ranks collide heavily."""
    rng = np.random.default_rng(seed)
    y_val = np.concatenate([np.full(n, name) for name, n in class_sizes.items()])
    n = y_val.shape[0]
    shift = np.array([list(class_sizes).index(name) for name in y_val]) * 0.8
    probas = rng.dirichlet(np.full(N_CLASSES, 0.4), size=n) ** (1.0 + shift[:, None])
    probas = probas / probas.sum(axis=1, keepdims=True)
    p_values = {c: rng.uniform(size=n) ** (1.0 + shift) for c in range(N_CLASSES)}
    if tied:
        probas = np.round(probas, 1)
        probas = probas / probas.sum(axis=1, keepdims=True).clip(min=1e-9)
        probas[::2] = [1.0, 0.0, 0.0]
        p_values = {c: np.round(v, 1) for c, v in p_values.items()}
    return probas, p_values, y_val


def _objective(mode, flags, y_val, target):
    """Achieved objective recomputed from flags alone, over the classes that clear the row floor."""
    floor = int(np.ceil(1.0 / target - 1e-9))
    rates = [float(np.mean(flags[y_val == c])) for c in np.unique(y_val) if np.sum(y_val == c) >= floor]
    if mode == 'pooled':
        return float(np.mean(flags))
    return max(rates) if mode == 'per_class' else float(np.mean(rates))


@pytest.mark.parametrize(['rule'], [[rule] for rule in NOVELTY_RULES])
@pytest.mark.parametrize(['mode'], [[mode] for mode in FA_MODES])
@pytest.mark.parametrize(['target'], [[target] for target in DEFAULT_FA_TARGETS])
@pytest.mark.parametrize(['tied'], [[False], [True]])
def test_fa_mode_objective_never_exceeds_target(rule, mode, target, tied):
    probas, p_values, y_val = _class_labeled_sample(5, {'a': 3000, 'b': 800, 'c': 150, 'd': 40}, tied)
    selected = select_thresholds(rule, probas, p_values, target, mode, y_val)
    flags = apply_novelty_rule(rule, probas, p_values, selected['tau'], selected['alpha'])
    assert _objective(mode, flags, y_val, target) <= target
    assert selected['achieved_fa'] == float(np.mean(flags))


@pytest.mark.parametrize(['rule'], [[rule] for rule in NOVELTY_RULES])
def test_fa_mode_pooled_with_labels_matches_default(rule):
    probas, p_values, y_val = _class_labeled_sample(5, {'a': 3000, 'b': 800}, False)
    assert select_thresholds(rule, probas, p_values, 0.05, 'pooled', y_val) == select_thresholds(
        rule, probas, p_values, 0.05
    )


@pytest.mark.parametrize(['mode'], [['class_balanced'], ['per_class']])
def test_fa_mode_row_floor_excludes_small_classes(mode):
    probas, p_values, y_val = _class_labeled_sample(9, {'a': 2000, 'b': 20, 'c': 19}, False)
    selected = select_thresholds('confidence', probas, p_values, 0.05, mode, y_val)
    assert selected['excluded_classes'] == ['c']
    assert 'fallback' not in selected


def test_fa_mode_floor_depends_on_target():
    probas, p_values, y_val = _class_labeled_sample(9, {'a': 2000, 'b': 99, 'c': 100}, False)
    assert select_thresholds('confidence', probas, p_values, 0.01, 'per_class', y_val)['excluded_classes'] == ['b']
    assert select_thresholds('confidence', probas, p_values, 0.05, 'per_class', y_val)['excluded_classes'] == []


def test_fa_mode_falls_back_to_pooled_when_no_class_constrains():
    probas, p_values, y_val = _class_labeled_sample(9, {'a': 30, 'b': 30}, False)
    selected = select_thresholds('confidence', probas, p_values, 0.01, 'per_class', y_val)
    pooled = select_thresholds('confidence', probas, p_values, 0.01)
    assert selected['fallback'] == 'pooled'
    assert selected['excluded_classes'] == ['a', 'b']
    assert (selected['tau'], selected['alpha']) == (pooled['tau'], pooled['alpha'])


def test_fa_mode_rejects_missing_labels_and_unknown_mode(known_class_splits):
    (probas_val, p_val), _ = known_class_splits
    for mode in ('class_balanced', 'per_class'):
        with pytest.raises(ValueError, match='y_val'):
            select_thresholds('confidence', probas_val, p_val, 0.05, mode)
    with pytest.raises(ValueError, match='bogus'):
        select_thresholds('confidence', probas_val, p_val, 0.05, 'bogus')


def test_combined_class_balanced_pooled_achieved_fa_can_exceed_target():
    # Classes the combined rule flags rarely (tiny shift) are small; the large classes flag often, so the class mean
    # sits at target while the pooled achieved_fa, which weights by rows, is far above it.
    target = 0.1
    rng = np.random.default_rng(3)
    sizes = {'quiet_a': 400, 'quiet_b': 400, 'loud_a': 3000, 'loud_b': 3000}
    y_val = np.concatenate([np.full(n, name) for name, n in sizes.items()])
    loud = np.isin(y_val, ['loud_a', 'loud_b'])
    n = y_val.shape[0]
    conf_top = np.where(loud, rng.uniform(0.3, 0.8, n), rng.uniform(0.9, 1.0, n))
    probas = np.stack([conf_top, (1.0 - conf_top) * 0.6, (1.0 - conf_top) * 0.4], axis=1)
    p_values = {c: np.where(loud, rng.uniform(0.0, 0.5, n), rng.uniform(0.5, 1.0, n)) for c in range(N_CLASSES)}

    selected = select_thresholds('combined', probas, p_values, target, 'class_balanced', y_val)
    flags = apply_novelty_rule('combined', probas, p_values, selected['tau'], selected['alpha'])
    class_rates = [float(np.mean(flags[y_val == c])) for c in sizes]

    assert float(np.mean(class_rates)) <= target
    assert selected['excluded_classes'] == []
    assert selected['achieved_fa'] == float(np.mean(flags))
    assert selected['achieved_fa'] > target
