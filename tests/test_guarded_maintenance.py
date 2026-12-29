import json
import logging
import sys

import numpy as np
import pandas as pd
import pytest

from firce.runtime import guarded
from firce.runtime.constants import FULL_DROP_COLS, GT_LABEL_COL
from firce.runtime.guarded import split_holdout
from firce.runtime.retraining import retrain_runtime
from firce.runtime.sim_types import SimulationRuntime
from firce.utils.arg_parser import parse_sim_args
from firce.utils.circular_logger import CircularDequeLogger
from firce.utils.perf_stats import PerformanceStats
from tests.test_retraining import ROLLING_COLUMNS as BASE_COLUMNS
from tests.test_retraining import _make_config, _make_multiclass_rows, _StubMonitor

ROLLING_COLUMNS = [*BASE_COLUMNS, GT_LABEL_COL]


def _rows_with_truth(logged_labels=None):
    df = _make_multiclass_rows()
    df[GT_LABEL_COL] = df['MC_Label']
    if logged_labels is not None:
        df['MC_Label'] = logged_labels
    return df


def _runtime(tmp_path, **overrides):
    config = _make_config(tmp_path, guarded=True, **overrides)
    rolling = CircularDequeLogger(None, max_rows=200, columns=ROLLING_COLUMNS)
    for row in _rows_with_truth().itertuples(index=False, name=None):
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
    assert (rollback['promoted_f1'], rollback['predecessor_f1']) == (0.4, 0.7)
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
    df = _rows_with_truth()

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


def _separable_rows(logged):
    """60 rows whose true label is set by flow_duration; `logged` overrides the logged label per row."""
    df = _make_multiclass_rows()
    df['flow_duration'] = np.arange(60, dtype=float)
    truth = np.where(df['flow_duration'] < 20, 'Benign', np.where(df['flow_duration'] < 40, 'PortScan', 'XMasAttack'))
    df[GT_LABEL_COL] = truth
    df['MC_Label'] = truth if logged is None else logged(truth)
    return df


def _fill(runtime, df):
    runtime.rolling = CircularDequeLogger(None, max_rows=200, columns=ROLLING_COLUMNS)
    for row in df.itertuples(index=False, name=None):
        runtime.rolling.append(list(row))


def test_incumbent_is_scored_against_ground_truth_not_logged_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    shift = {'Benign': 'PortScan', 'PortScan': 'XMasAttack', 'XMasAttack': 'Benign'}
    wrong = lambda truth: np.array([shift[t] for t in truth])  # noqa: E731
    # Bootstrap an incumbent that learned the shifted labels, so it is wrong against the truth.
    _fill(runtime, _separable_rows(wrong))
    runtime.config = runtime.config.model_copy(update={'guarded': False})
    retrain_runtime(runtime)
    runtime.config = runtime.config.model_copy(update={'guarded': True})
    incumbent = guarded.current_artifacts(runtime)
    # Fit slice is logged correctly; the holdout tail is logged with the incumbent's wrong labels.
    tail_wrong = lambda truth: np.concatenate([truth[:48], wrong(truth)[48:]])  # noqa: E731
    _fill(runtime, _separable_rows(tail_wrong))

    retrain_runtime(runtime)

    entry = runtime.guarded_log[-1]
    assert entry['decision'] == 'promote'
    assert entry['incumbent_f1'] < 1.0
    assert entry['candidate_f1'] > entry['incumbent_f1']
    assert runtime.model is not incumbent[2]
    assert {e['label_source'] for e in runtime.guarded_log} == {'buffer_ground_truth'}


def test_ground_truth_column_never_reaches_features_or_monitor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    # A numeric ground truth would be picked up by select_dtypes if it were not dropped.
    assert GT_LABEL_COL in FULL_DROP_COLS
    _script_scores(monkeypatch, [0.5, 0.6])

    retrain_runtime(runtime)

    assert runtime.scaler.n_features_in_ == len(runtime.scaler.feature_names_in_)
    assert GT_LABEL_COL not in runtime.scaler.feature_names_in_
    monitor_x, _ = runtime.monitor.fit_calls[-1]
    assert monitor_x.shape[1] == runtime.scaler.n_features_in_


def test_monitor_refit_only_on_promote(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path, guarded_delta=0.1)
    fits = len(runtime.monitor.fit_calls)
    _script_scores(monkeypatch, [0.5, 0.55])  # defer

    retrain_runtime(runtime)
    assert len(runtime.monitor.fit_calls) == fits

    _script_scores(monkeypatch, [0.5, 0.9])  # promote
    retrain_runtime(runtime)
    assert len(runtime.monitor.fit_calls) == fits + 1


def test_monitor_refit_after_rollback_restores_consistency(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    _script_scores(monkeypatch, [0.5, 0.6])
    retrain_runtime(runtime)
    fits = len(runtime.monitor.fit_calls)
    _script_scores(monkeypatch, [0.4, 0.7, 0.7, 0.2])  # rollback, then defer

    retrain_runtime(runtime)

    assert [e['decision'] for e in runtime.guarded_log] == ['promote', 'rollback', 'defer']
    assert len(runtime.monitor.fit_calls) == fits + 1


def test_rollback_and_keep_entries_use_promoted_and_predecessor_keys(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    _script_scores(monkeypatch, [0.5, 0.6])
    retrain_runtime(runtime)
    _script_scores(monkeypatch, [0.7, 0.6, 0.7, 0.1])

    with caplog.at_level(logging.INFO, logger='firce.runtime.guarded'):
        retrain_runtime(runtime)

    keep = runtime.guarded_log[1]
    assert keep['decision'] == 'keep'
    assert (keep['promoted_f1'], keep['predecessor_f1']) == (0.7, 0.6)
    assert 'candidate_f1' not in keep
    assert 'promoted macro-F1 0.7000, predecessor macro-F1 0.6000' in caplog.text


def test_empty_holdout_defers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    one_row = _rows_with_truth().iloc[:1]
    fit, hold = split_holdout(one_row, 0.2)
    assert hold.empty

    changed = guarded.apply_guarded_policy(runtime, guarded.current_artifacts(runtime), hold)

    assert changed is False
    assert runtime.guarded_log[-1]['decision'] == 'defer'
    assert runtime.guarded_log[-1]['reason'] == 'empty holdout'


def test_holdout_without_ground_truth_defers_instead_of_using_logged_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    holdout = _rows_with_truth().iloc[-5:].copy()
    holdout[GT_LABEL_COL] = np.nan

    guarded.apply_guarded_policy(runtime, guarded.current_artifacts(runtime), holdout)

    assert runtime.guarded_log[-1]['reason'] == 'no ground truth'
    assert runtime.guarded_log[-1]['label_source'] == 'buffer_ground_truth'


def test_decisions_are_written_and_counted(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    _script_scores(monkeypatch, [0.5, 0.6])
    retrain_runtime(runtime)
    path = tmp_path / 'out' / 'x_guarded_decisions.json'

    with caplog.at_level(logging.INFO, logger='firce.runtime.guarded'):
        guarded.report_guarded_decisions(runtime.guarded_log, path)

    written = json.loads(path.read_text())
    assert [e['decision'] for e in written] == ['promote']
    assert written[0]['label_source'] == 'buffer_ground_truth'
    assert '[==OVERALL SIM STATS==] Guarded Promotions: 1' in caplog.text
    assert '[==OVERALL SIM STATS==] Guarded Deferrals: 0' in caplog.text


def test_pipeline_writes_decisions_only_when_guarded(tmp_path, monkeypatch):
    from firce.pipelines import simulation_pipeline

    monkeypatch.chdir(tmp_path)
    runtime = _runtime(tmp_path)
    runtime.config = runtime.config.model_copy(update={'aggregated_path': tmp_path / 'CETrain' / 'agg.csv'})
    runtime.guarded_log.append({'decision': 'defer', 'reason': 'empty holdout', 'label_source': 'buffer_ground_truth'})
    monkeypatch.setattr(simulation_pipeline, 'initialize_simulation_runtime', lambda config: runtime)
    monkeypatch.setattr(simulation_pipeline, '_run_fixed_chunk_loop', lambda rt: None)
    monkeypatch.setattr(simulation_pipeline, 'plot_results', lambda *args: None)

    simulation_pipeline.run_simulation_pipeline(runtime.config)

    files = list((tmp_path / 'logging').rglob('*guarded_decisions.json'))
    assert len(files) == 1
    files[0].unlink()
    runtime.config = runtime.config.model_copy(update={'guarded': False})
    simulation_pipeline.run_simulation_pipeline(runtime.config)
    assert not list((tmp_path / 'logging').rglob('*guarded_decisions.json'))
