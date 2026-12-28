import numpy as np
import pandas as pd
import pytest

from sklearn.tree import DecisionTreeClassifier

from firce.conformalEval.approx_cce import ApproxCrossConformalEvaluator
from firce.conformalEval.cce import CrossConformalEvaluator
from firce.conformalEval.conformal_evaluators import ConformalEvaluator
from firce.conformalEval.ice import InductiveConformalEvaluator
from firce.conformalEval.tce import ApproximateTransductiveConformalEvaluator
from firce.drift_monitor.conformal_monitor import ConformalDriftMonitor
from firce.utils.config import CEType
from firce.utils.perf_stats import PerformanceStats


def _make_binary_data(n=90, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float64)
    y = (X[:, 0] > 0.0).astype(int)
    return X, y


EVALUATOR_FACTORIES = {
    'ice': lambda: InductiveConformalEvaluator(
        DecisionTreeClassifier(random_state=0), calibration_split=0.3, random_state=0
    ),
    'cce': lambda: CrossConformalEvaluator(DecisionTreeClassifier(random_state=0), folds=3, random_state=0),
    'approx_tce': lambda: ApproximateTransductiveConformalEvaluator(DecisionTreeClassifier(random_state=0)),
    'approx_cce': lambda: ApproxCrossConformalEvaluator(
        DecisionTreeClassifier(random_state=0), folds=3, random_state=0
    ),
}


@pytest.mark.parametrize('evaluator_name', list(EVALUATOR_FACTORIES))
def test_calibrate_produces_per_class_thresholds(evaluator_name):
    X, y = _make_binary_data()
    evaluator = EVALUATOR_FACTORIES[evaluator_name]()

    evaluator.calibrate(X, y, PerformanceStats())
    thresholds = evaluator.get_thresholds()

    assert set(thresholds.keys()) == {0, 1}
    for thresh in thresholds.values():
        assert 0.0 <= thresh <= 1.0


@pytest.mark.parametrize('evaluator_name', list(EVALUATOR_FACTORIES))
def test_predict_p_values_are_valid_and_match_known_classes(evaluator_name):
    X, y = _make_binary_data()
    evaluator = EVALUATOR_FACTORIES[evaluator_name]()
    evaluator.calibrate(X, y, PerformanceStats())

    result = evaluator.predict_p_values(X[:10])

    assert set(result.keys()) == {'class', 'p_value'}
    assert len(result['class']) == 10
    assert len(result['p_value']) == 10
    assert set(np.asarray(result['class']).tolist()) <= {0, 1}
    assert np.all((np.asarray(result['p_value']) >= 0.0) & (np.asarray(result['p_value']) <= 1.0))


@pytest.mark.parametrize(
    'ce_type,extra_kwargs',
    [
        (CEType.ICE, {'calibration_split': 0.3, 'random_state': 0}),
        (CEType.CCE, {'folds': 3, 'random_state': 0}),
        (CEType.APPROX_TCE, {}),
        (CEType.APPROX_CCE, {'folds': 3, 'random_state': 0}),
    ],
)
def test_conformal_evaluator_wrapper_binary_detect_drift(ce_type, extra_kwargs):
    X, y = _make_binary_data()
    ce = ConformalEvaluator(ce_type, DecisionTreeClassifier(random_state=0), **extra_kwargs)
    ce.calibrate(X, y, PerformanceStats())

    single_row = X[[0]]
    drift_flags = ce.detect_drift(single_row)

    assert drift_flags.shape == (1,)
    assert drift_flags.dtype == bool


@pytest.mark.parametrize(
    'ce_type,extra_kwargs',
    [
        (CEType.ICE, {'calibration_split': 0.3, 'random_state': 0}),
        (CEType.CCE, {'folds': 3, 'random_state': 0}),
        (CEType.APPROX_TCE, {}),
        (CEType.APPROX_CCE, {'folds': 3, 'random_state': 0}),
    ],
)
def test_conformal_drift_monitor_binary_fit_and_detect(ce_type, extra_kwargs):
    X, y = _make_binary_data()
    monitor = ConformalDriftMonitor(ce_type, DecisionTreeClassifier(random_state=0), **extra_kwargs)

    monitor.fit(X, y, PerformanceStats())
    result = monitor.detect(X[[0]])

    assert result.row_flags.shape == (1,)
    assert result.row_flags.dtype == bool
    assert result.chunk_drift == bool(result.row_flags.any())
    assert result.metadata['chunk_size'] == 1


@pytest.mark.parametrize(
    'raw',
    [
        {'class': np.array([0]), 'p_value': np.array([0.01])},
        pd.DataFrame({'class': [0], 'p_value': [0.01]}),
        np.array([0.01]),
        0.01,
    ],
    ids=['dict', 'dataframe', 'array_1d', 'scalar'],
)
@pytest.mark.parametrize('pval_scale,expected', [(1.0, True), (90.0, False)])
def test_detect_drift_accepts_every_p_value_shape(raw, pval_scale, expected):
    X, y = _make_binary_data()
    ce = ConformalEvaluator(CEType.ICE, DecisionTreeClassifier(random_state=0), calibration_split=0.3, random_state=0)
    ce.calibrate(X, y, PerformanceStats())
    ce.thresholds = {0: 0.05, 1: 0.05}

    def scaled(r):
        if isinstance(r, dict):
            return {'class': r['class'], 'p_value': r['p_value'] * pval_scale}
        if isinstance(r, pd.DataFrame):
            return r.assign(p_value=r['p_value'] * pval_scale)
        return r * pval_scale

    ce.evaluator.predict_p_values = lambda _X: scaled(raw)

    assert ce.detect_drift(X[[0]]).tolist() == [expected]


def test_detect_drift_rejects_unknown_p_value_shape():
    X, y = _make_binary_data()
    ce = ConformalEvaluator(CEType.ICE, DecisionTreeClassifier(random_state=0), calibration_split=0.3, random_state=0)
    ce.calibrate(X, y, PerformanceStats())
    ce.evaluator.predict_p_values = lambda _X: 'bad'

    with pytest.raises(ValueError, match='Unexpected p_values format'):
        ce.detect_drift(X[[0]])
