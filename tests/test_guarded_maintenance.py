import logging
import sys

import numpy as np
import pandas as pd
import pytest

from firce.runtime import guarded
from firce.runtime.guarded import split_holdout
from firce.runtime.retraining import retrain_runtime
from firce.runtime.sim_types import SimulationRuntime
from firce.utils.arg_parser import parse_sim_args
from firce.utils.circular_logger import CircularDequeLogger
from firce.utils.perf_stats import PerformanceStats
from tests.test_retraining import ROLLING_COLUMNS, _make_config, _make_multiclass_rows, _StubMonitor


def _runtime(tmp_path, **overrides):
    config = _make_config(tmp_path, guarded=True, **overrides)
    rolling = CircularDequeLogger(None, max_rows=200, columns=ROLLING_COLUMNS)
    for row in _make_multiclass_rows().itertuples(index=False, name=None):
        rolling.append(list(row))
    runtime = SimulationRuntime(
        config=config,
        perf_stats=PerformanceStats(),
        sig_controller=None,
        rolling=rolling,
        scaler=None,
        pca=None,
        model=None,
        monitor=_StubMonitor(),
        train_df=pd.DataFrame(),
    )
    # Bootstrap incumbent via an unguarded retrain on the same buffer.
    runtime.config = config.model_copy(update={'guarded': False})
    retrain_runtime(runtime)
    runtime.config = config
    return runtime


def _script_scores(monkeypatch, scores):
    """Make score_macro_f1 return scripted values keyed by the artifact identity order of calls."""
    calls = iter(scores)
    monkeypatch.setattr(guarded, 'score_macro_f1', lambda runtime, artifacts, df: next(calls))


def _parse(monkeypatch, *extra):
    monkeypatch.setattr(sys, 'argv', ['firce', 'agg.csv', 'flows.csv', *extra])
    return parse_sim_args()


def test_split_holdout_takes_newest_fraction():
    df = pd.DataFrame({'a': range(10)})

    fit, hold = split_holdout(df, 0.2)

    assert fit['a'].tolist() == list(range(8))
    assert hold['a'].tolist() == [8, 9]


def test_promote_when_candidate_meets_incumbent(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    incumbent = guarded.current_artifacts(runtime)
    _script_scores(monkeypatch, [0.5, 0.5])  # incumbent, candidate: equal with delta 0 promotes

    with caplog.at_level(logging.INFO, logger='firce.runtime.guarded'):
        retrain_runtime(runtime)

    entry = runtime.guarded_log[-1]
    assert entry['decision'] == 'promote'
    assert entry['candidate_f1'] == 0.5
    assert entry['incumbent_f1'] == 0.5
    assert runtime.model is not incumbent[2]
    assert 'promote' in caplog.text


def test_defer_keeps_incumbent_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path, guarded_delta=0.1)
    incumbent = guarded.current_artifacts(runtime)
    _script_scores(monkeypatch, [0.5, 0.55])  # candidate short of incumbent + delta

    retrain_runtime(runtime)

    entry = runtime.guarded_log[-1]
    assert entry['decision'] == 'defer'
    assert (entry['incumbent_f1'], entry['candidate_f1']) == (0.5, 0.55)
    assert all(a is b for a, b in zip(guarded.current_artifacts(runtime), incumbent, strict=True))
    assert runtime.guarded_pending is None


def test_candidate_is_trained_on_remaining_fraction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    seen = []
    import firce.runtime.retraining as retraining

    real = retraining._train_candidate
    monkeypatch.setattr(retraining, '_train_candidate', lambda rt, df: seen.append(len(df)) or real(rt, df))
    _script_scores(monkeypatch, [0.5, 0.4])

    retrain_runtime(runtime)

    assert seen == [48]


def test_rollback_when_promoted_regresses_on_next_slice(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    bootstrap = guarded.current_artifacts(runtime)
    _script_scores(monkeypatch, [0.5, 0.6])
    retrain_runtime(runtime)
    promoted_entry = runtime.guarded_log[-1]
    assert promoted_entry['rollback'] == 'not evaluated'
    # next retrain: rollback check (promoted 0.4 < predecessor 0.7), then candidate vs restored incumbent
    _script_scores(monkeypatch, [0.4, 0.7, 0.7, 0.2])

    retrain_runtime(runtime)

    decisions = [e['decision'] for e in runtime.guarded_log]
    assert decisions == ['promote', 'rollback', 'defer']
    rollback = runtime.guarded_log[1]
    assert (rollback['candidate_f1'], rollback['incumbent_f1']) == (0.4, 0.7)
    assert promoted_entry['rollback'] == 'rolled back'
    assert all(a is b for a, b in zip(guarded.current_artifacts(runtime), bootstrap, strict=True))


def test_promotion_kept_when_next_slice_does_not_regress(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    _script_scores(monkeypatch, [0.5, 0.6])
    retrain_runtime(runtime)
    _script_scores(monkeypatch, [0.7, 0.6, 0.7, 0.1])

    retrain_runtime(runtime)

    assert [e['decision'] for e in runtime.guarded_log] == ['promote', 'keep', 'defer']
    assert runtime.guarded_log[0]['rollback'] == 'kept'


def test_last_promotion_logs_rollback_not_evaluated_when_stream_ends(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    _script_scores(monkeypatch, [0.5, 0.6])

    with caplog.at_level(logging.INFO, logger='firce.runtime.guarded'):
        retrain_runtime(runtime)

    assert runtime.guarded_log[-1]['decision'] == 'promote'
    assert runtime.guarded_log[-1]['rollback'] == 'not evaluated'
    assert 'rollback: not evaluated' in caplog.text


def test_score_macro_f1_is_in_unit_interval_for_real_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    df = _make_multiclass_rows()

    score = guarded.score_macro_f1(runtime, guarded.current_artifacts(runtime), df)

    assert 0.0 <= score <= 1.0
    assert np.isfinite(score)


def test_guarded_off_by_default_leaves_log_empty(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    runtime.config = runtime.config.model_copy(update={'guarded': False})

    retrain_runtime(runtime)

    assert runtime.guarded_log == []


def test_cli_flag_defaults(monkeypatch):
    args = _parse(monkeypatch)

    assert args.guarded is False
    assert args.guardedHoldout == 0.2
    assert args.guardedDelta == 0.0


@pytest.mark.parametrize('value', ['0', '1', '-0.1', '1.5'])
def test_cli_rejects_holdout_outside_open_unit_interval(monkeypatch, value):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, '--guardedHoldout', value)


@pytest.mark.parametrize('value', [0.0, 1.0, -0.2])
def test_config_rejects_holdout_outside_open_unit_interval(tmp_path, value):
    with pytest.raises(ValueError, match='guarded_holdout'):
        _make_config(tmp_path, guarded_holdout=value)


def test_config_accepts_guarded_fields(tmp_path):
    config = _make_config(tmp_path, guarded=True, guarded_holdout=0.3, guarded_delta=0.02)

    assert (config.guarded, config.guarded_holdout, config.guarded_delta) == (True, 0.3, 0.02)
