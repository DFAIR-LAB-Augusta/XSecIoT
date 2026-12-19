"""Tests for Study A evaluation (issue #181); synthetic ScoredSplit objects, no model training."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from firce.experiments.scoring import ScoredSplit
from firce.experiments.study_a import (
    _delay_metrics,
    _recall_metrics,
    build_scores_frame,
    build_sessions,
    evaluate_seed,
    make_run_id,
    novelty_scores,
    summarize,
    write_results,
)
from firce.novelty.decision_rules import NOVELTY_RULES
from firce.novelty.thresholds import DEFAULT_FA_TARGETS, FA_MODES

KNOWN = ['benign', 'dos']
HELD_OUT = ['scan']


def _split(n_known, n_unknown, seed, devices=('d1', 'd2')):
    rng = np.random.default_rng(seed)
    n = n_known + n_unknown
    y_true = np.array(['benign', 'dos'] * (n_known // 2) + ['scan'] * n_unknown)
    unknown = y_true == 'scan'
    top = np.where(unknown, rng.uniform(0.4, 0.8, n), rng.uniform(0.6, 1.0, n))
    probas = np.stack([top, 1.0 - top], axis=1)
    flip = y_true == 'dos'
    probas[flip] = probas[flip][:, ::-1]
    p_values = {name: np.where(unknown, rng.uniform(0.0, 0.3, n), rng.uniform(0.0, 1.0, n)) for name in KNOWN}
    return ScoredSplit(
        probas=probas,
        p_values=p_values,
        y_true=y_true,
        device=np.array([devices[i % len(devices)] for i in range(n)]),
        timestamp=np.arange(n, dtype=float) * 60.0,
    )


@pytest.fixture(scope='module')
def fixture_rows():
    val = _split(6000, 0, seed=1)
    stream = _split(6000, 300, seed=2)
    return val, stream, evaluate_seed(val, stream, HELD_OUT, KNOWN)


def test_study_a_one_row_per_rule_and_target(fixture_rows):
    _, _, rows = fixture_rows
    assert [(r['rule'], r['target_fa'], r['fa_mode']) for r in rows] == [
        (r, t, m) for r in NOVELTY_RULES for t in DEFAULT_FA_TARGETS for m in FA_MODES
    ]
    for row in rows:
        assert abs(row['stream_known_fa'] - row['target_fa']) <= 0.03
        assert row['val_fa'] <= row['target_fa']
        assert set(row['val_fa_by_class']) == set(KNOWN)
        assert set(row['stream_known_fa_by_class']) == set(KNOWN)
        assert row['fa_excluded_classes'] == []


PINNED_METRICS = [
    'tau',
    'alpha',
    'val_fa',
    'stream_known_fa',
    'unknown_precision',
    'unknown_recall',
    'unknown_f1',
    'auroc',
    'auprc',
    'alert_burden',
    'closed_macro_f1',
    'n_attack_sessions',
    'n_detected',
    'median_delay_s',
    'median_delay_flows',
    'stable_fa_rate',
]
# Captured from base commit 68f6047 (before fa_mode existed) by running the fixture above against that
# commit's code, one list per (rule, target_fa) in PINNED_METRICS order; compared to 1e-5.
PRE_CHANGE_ROWS = {
    ('confidence', 0.01): [
        0.603859,
        0.0,
        0.01,
        0.0095,
        0.733645,
        0.523333,
        0.610895,
        0.873752,
        0.60359,
        0.033968,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.0095,
    ],
    ('confidence', 0.05): [
        0.620038,
        0.0,
        0.05,
        0.052833,
        0.346392,
        0.56,
        0.428025,
        0.873752,
        0.60359,
        0.076984,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.052833,
    ],
    ('confidence', 0.1): [
        0.639779,
        0.0,
        0.1,
        0.111,
        0.215548,
        0.61,
        0.318538,
        0.873752,
        0.60359,
        0.134762,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.111,
    ],
    ('conformal', 0.01): [
        1.0,
        0.102763,
        0.01,
        0.0135,
        0.276786,
        0.103333,
        0.150485,
        0.954662,
        0.349582,
        0.017778,
        1.0,
        2,
        2,
        900.0,
        7.5,
        0.0135,
    ],
    ('conformal', 0.05): [
        1.0,
        0.231566,
        0.05,
        0.055,
        0.366603,
        0.636667,
        0.465286,
        0.954662,
        0.349582,
        0.082698,
        1.0,
        2,
        2,
        120.0,
        1.0,
        0.055,
    ],
    ('conformal', 0.1): [
        1.0,
        0.320339,
        0.1,
        0.1015,
        0.330033,
        1.0,
        0.496278,
        0.954662,
        0.349582,
        0.144286,
        1.0,
        2,
        2,
        0.0,
        0.0,
        0.1015,
    ],
    ('combined', 0.01): [
        0.640369,
        0.321429,
        0.01,
        0.008333,
        0.785408,
        0.61,
        0.686679,
        0.933128,
        0.664994,
        0.036984,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.008333,
    ],
    ('combined', 0.05): [
        0.690985,
        0.474859,
        0.05,
        0.051333,
        0.413333,
        0.723333,
        0.526061,
        0.933128,
        0.664994,
        0.083333,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.051333,
    ],
    ('combined', 0.1): [
        0.728056,
        0.565842,
        0.1,
        0.102833,
        0.28588,
        0.823333,
        0.424399,
        0.933128,
        0.664994,
        0.137143,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.102833,
    ],
    ('margin', 0.01): [
        0.207717,
        0.0,
        0.01,
        0.0095,
        0.733645,
        0.523333,
        0.610895,
        0.873752,
        0.60359,
        0.033968,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.0095,
    ],
    ('margin', 0.05): [
        0.240075,
        0.0,
        0.05,
        0.052833,
        0.346392,
        0.56,
        0.428025,
        0.873752,
        0.60359,
        0.076984,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.052833,
    ],
    ('margin', 0.1): [
        0.279558,
        0.0,
        0.1,
        0.111,
        0.215548,
        0.61,
        0.318538,
        0.873752,
        0.60359,
        0.134762,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.111,
    ],
    ('entropy', 0.01): [
        0.968649,
        0.0,
        0.01,
        0.0095,
        0.733645,
        0.523333,
        0.610895,
        0.873752,
        0.60359,
        0.033968,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.0095,
    ],
    ('entropy', 0.05): [
        0.958015,
        0.0,
        0.05,
        0.052833,
        0.346392,
        0.56,
        0.428025,
        0.873752,
        0.60359,
        0.076984,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.052833,
    ],
    ('entropy', 0.1): [
        0.942866,
        0.0,
        0.1,
        0.111,
        0.215548,
        0.61,
        0.318538,
        0.873752,
        0.60359,
        0.134762,
        1.0,
        2,
        2,
        60.0,
        0.5,
        0.111,
    ],
}


def test_study_a_pooled_rows_equal_pre_change_rows(fixture_rows):
    _, _, rows = fixture_rows
    pooled = [r for r in rows if r['fa_mode'] == 'pooled']
    assert len(pooled) == len(PRE_CHANGE_ROWS)
    for row in pooled:
        expected = PRE_CHANGE_ROWS[(row['rule'], row['target_fa'])]
        for metric, want in zip(PINNED_METRICS, expected, strict=True):
            if want is None:
                assert row[metric] is None, (row['rule'], row['target_fa'], metric)
            else:
                assert row[metric] == pytest.approx(want, abs=1e-5), (row['rule'], row['target_fa'], metric)


def test_study_a_closed_world_maps_argmax_to_class_names(fixture_rows):
    val, stream, rows = fixture_rows
    assert rows[0]['closed_macro_f1'] == pytest.approx(1.0)
    swapped = evaluate_seed(val, stream, HELD_OUT, list(reversed(KNOWN)))
    assert swapped[0]['closed_macro_f1'] == pytest.approx(0.0)


def test_study_a_rejects_misaligned_class_names(fixture_rows):
    val, stream, _ = fixture_rows
    with pytest.raises(ValueError, match='class_names'):
        evaluate_seed(val, stream, HELD_OUT, ['benign'])


def _timeline(times, labels, device='d1'):
    n = len(times)
    return ScoredSplit(
        probas=np.full((n, 2), 0.5),
        p_values={'a': np.full(n, 0.5)},
        y_true=np.array(labels),
        device=np.array([device] * n),
        timestamp=np.array(times, dtype=float),
    )


def test_study_a_two_bursts_make_two_attack_sessions():
    times = [0, 60, 600, 660, 10000, 10060, 12000]
    labels = ['benign', 'benign', 'scan', 'scan', 'scan', 'scan', 'benign']
    sessions = build_sessions(_timeline(times, labels), HELD_OUT, lookback_s=1800)
    attacks = [s for s in sessions if s['session_type'] == 'attack']
    assert [s['change_point'] for s in attacks] == [600.0, 10000.0]
    assert list(attacks[0]['index']) == [0, 1, 2, 3]
    assert list(attacks[1]['index']) == [4, 5]


def test_study_a_stable_sessions_contain_no_held_out_flow():
    times = list(range(0, 8000, 100))
    labels = ['scan' if 3000 <= t < 3500 else 'benign' for t in times]
    stream = _timeline(times, labels)
    stable = [s for s in build_sessions(stream, HELD_OUT, lookback_s=1800) if s['session_type'] == 'stable']
    assert stable
    for session in stable:
        assert 'scan' not in stream.y_true[session['index']]
        assert session['change_point'] is None


def test_study_a_delay_metrics_on_known_burst(fixture_rows):
    _, _, rows = fixture_rows
    for row in rows:
        assert row['n_attack_sessions'] >= 1
        assert 0 <= row['n_detected'] <= row['n_attack_sessions']
        assert row['stable_fa_rate'] is not None


def test_study_a_write_results_layout_and_roundtrip(tmp_path, fixture_rows):
    val, stream, rows = fixture_rows
    other = evaluate_seed(val, _split(6000, 300, seed=3), HELD_OUT, KNOWN)
    frame = build_scores_frame(stream, rows)
    out = tmp_path / 'run'
    write_results(out, {'seeds': [0, 1]}, {0: rows, 1: other}, {0: frame, 1: frame})

    assert json.loads((out / 'config.json').read_text()) == {'seeds': [0, 1]}
    assert json.loads((out / 'seed_0' / 'metrics.json').read_text())[0]['rule'] == 'confidence'
    summary = pd.read_csv(out / 'summary.csv')
    assert len(summary) == len(NOVELTY_RULES) * len(DEFAULT_FA_TARGETS) * len(FA_MODES)
    assert not {'val_fa_by_class_mean', 'fa_excluded_classes_mean'} & set(summary.columns)
    assert 'fa_mode' in summary.columns
    assert {'auroc_mean', 'auroc_std', 'stream_known_fa_mean', 'median_delay_s_mean', 'n_seeds'} <= set(summary.columns)
    assert (summary['n_seeds'] == 2).all()

    back = pd.read_parquet(out / 'seed_1' / 'scores.parquet')
    pd.testing.assert_frame_equal(back, frame)
    flag_columns = [c for c in back.columns if c.startswith('flag_')]
    assert len(flag_columns) == len(rows)
    assert {'device', 'timestamp', 'y_true', 'max_softmax', 'max_p'} <= set(back.columns)


def test_study_a_make_run_id_format():
    assert re.fullmatch(r'\d{8}T\d{6}Z-([0-9a-f]{4,40}|nogit)', make_run_id())


def test_summarize_non_null_counts():
    base = {'rule': 'r', 'target_fa': 0.05, 'fa_mode': 'pooled'}
    per_seed = {
        0: [{**base, 'median_delay_s': None, 'never_set': None}],
        1: [{**base, 'median_delay_s': 4.0, 'never_set': None}],
        2: [{**base, 'median_delay_s': None, 'never_set': None}],
    }
    row = summarize(per_seed).iloc[0]
    assert row['median_delay_s_n'] == 1
    assert row['median_delay_s_mean'] == 4.0
    assert row['never_set_n'] == 0
    assert np.isnan(row['never_set_mean'])
    assert row['n_seeds'] == 3


def _session_tables(sessions):
    keys = {'rule': 'confidence', 'target_fa': 0.05, 'fa_mode': 'pooled'}
    pooled = {0: [{**keys, 'alert_burden': 0.1}], 1: [{**keys, 'alert_burden': 0.3}]}
    values = {(0, 'a'): 0.1, (0, 'b'): 0.3, (1, 'a'): 0.5, (1, 'b'): 0.9}
    table = pd.DataFrame([
        {'seed': seed, 'session_id': sid, **keys, 'alert_burden': value}
        for (seed, sid), value in values.items()
        if sid in sessions
    ])
    return pooled, table


def test_summarize_session_std_is_std_of_session_seed_means():
    pooled, table = _session_tables({'a', 'b'})
    row = summarize(pooled, table).iloc[0]
    # session means over seeds: a = 0.3, b = 0.6
    assert row['alert_burden_session_std'] == pytest.approx(np.std([0.3, 0.6], ddof=1))
    assert row['alert_burden_std'] == pytest.approx(np.std([0.1, 0.3], ddof=1))
    assert row['alert_burden_mean'] == pytest.approx(0.2)
    assert row['n_sessions'] == 2
    assert row['n_seeds'] == 2


def test_summarize_one_session_has_empty_session_std():
    pooled, table = _session_tables({'a'})
    row = summarize(pooled, table).iloc[0]
    assert np.isnan(row['alert_burden_session_std'])
    assert row['n_sessions'] == 1
    assert row['alert_burden_std'] == pytest.approx(np.std([0.1, 0.3], ddof=1))


def test_summarize_without_sessions_has_no_session_columns():
    pooled, _ = _session_tables({'a'})
    assert not {c for c in summarize(pooled).columns if c.endswith('_session_std')} | {'n_sessions'} & set(
        summarize(pooled).columns
    )


def _recall_stream(provenance):
    # 100 big (detected) + 5 + 5 small (undetected) held-out rows, plus known rows
    y_true = np.array(['benign'] * 20 + ['scan'] * 100 + ['probe'] * 5 + ['worm'] * 5)
    n = y_true.size
    probas = np.tile([0.9, 0.1], (n, 1))
    return ScoredSplit(
        probas=probas,
        p_values={'benign': np.ones(n), 'dos': np.ones(n)},
        y_true=y_true,
        device=np.array(['d1'] * n),
        timestamp=np.arange(n, dtype=float) * 60.0,
        provenance=provenance,
    )


def test_study_a_macro_recall_is_not_dominated_by_large_class():
    stream = _recall_stream(None)
    flags = stream.y_true == 'scan'
    metrics = _recall_metrics(flags, stream, ['scan', 'probe', 'worm'])
    pooled = flags[np.isin(stream.y_true, ['scan', 'probe', 'worm'])].mean()
    assert metrics['unknown_recall_macro'] == pytest.approx(1 / 3)
    assert metrics['unknown_recall_macro'] < pooled
    assert metrics['recall_basis'] == 'all'
    assert metrics['unknown_recall_by_class']['scan'] == {'recall': 1.0, 'n': 100}


def test_study_a_supported_recall_differs_from_all_when_only_quarantine_flagged():
    provenance = np.array(['supported'] * 20 + ['quarantine:no_service'] * 100 + ['supported'] * 10)
    stream = _recall_stream(provenance)
    flags = stream.y_true == 'scan'
    metrics = _recall_metrics(flags, stream, ['scan', 'probe', 'worm'])
    assert metrics['recall_basis'] == 'supported'
    assert metrics['unknown_recall_supported'] == 0.0
    assert metrics['unknown_recall_macro'] == 0.0
    assert metrics['unknown_recall_macro_all'] == pytest.approx(1 / 3)
    assert 'scan' not in metrics['unknown_recall_by_class']
    assert metrics['unknown_recall_by_provenance']['scan'] == {'quarantine:no_service': {'recall': 1.0, 'n': 100}}


def test_study_a_summary_carries_macro_and_supported_recall():
    provenance = np.array(['supported'] * 20 + ['quarantine:no_service'] * 100 + ['supported'] * 10)
    stream = _recall_stream(provenance)
    row = {
        'rule': 'r',
        'target_fa': 0.01,
        'fa_mode': 'pooled',
        **_recall_metrics(stream.y_true == 'scan', stream, ['scan', 'probe', 'worm']),
    }
    table = summarize({0: [row], 1: [row]})
    for column in ('unknown_recall_macro', 'unknown_recall_macro_all', 'unknown_recall_supported'):
        assert f'{column}_mean' in table.columns
        assert f'{column}_std' in table.columns
    assert 'recall_basis_mean' not in table.columns


def _gt(rows):
    return pd.DataFrame(rows, columns=['tag', 'device', 'label', 'attempt', 'start_unix', 'end_unix'])


def _delay_row(stream, flags, gt_windows):
    sessions = build_sessions(stream, HELD_OUT, lookback_s=1800, gt_windows=gt_windows)
    return sessions, _delay_metrics(stream, np.asarray(flags, dtype=bool), sessions)


def test_study_a_gt_change_point_precedes_first_flow():
    stream = _timeline([0, 100, 700, 760, 5000], ['benign', 'benign', 'scan', 'scan', 'benign'])
    gt = _gt([['t', 'd1', 'scan', 1, 600.0, 800.0]])
    sessions, metrics = _delay_row(stream, [0, 0, 1, 1, 0], gt)
    attacks = [s for s in sessions if s['session_type'] == 'attack']
    assert [(s['change_point'], s['label']) for s in attacks] == [(600.0, 'scan')]
    assert list(attacks[0]['index']) == [0, 1, 2, 3]
    assert metrics['n_attack_sessions'] == 1
    assert metrics['n_detected'] == 1
    assert metrics['median_delay_s'] == 100.0
    assert metrics['median_delay_flows'] == 0
    assert metrics['detected_by_class'] == {'scan': {'sessions': 1, 'detected': 1}}


def test_study_a_gt_attempt_without_flows_is_undetected():
    stream = _timeline([0, 100, 5000], ['benign', 'benign', 'benign'])
    gt = _gt([['t', 'd1', 'scan', 1, 4900.0, 5100.0], ['t', 'd1', 'scan', 2, 9000.0, 9100.0]])
    _, metrics = _delay_row(stream, [0, 1, 1], gt)
    assert metrics['n_attack_sessions'] == 2
    assert metrics['n_attack_sessions_without_flows'] == 1
    assert metrics['n_detected'] == 1
    assert metrics['detected_by_class'] == {'scan': {'sessions': 2, 'detected': 1}}


def test_study_a_known_class_gt_window_removes_stable_window():
    times = list(range(0, 5400, 100))
    stream = _timeline(times, ['benign'] * len(times))
    plain = [s for s in build_sessions(stream, HELD_OUT, 1800) if s['session_type'] == 'stable']
    gt = _gt([['t', 'd1', 'dos', 1, 2000.0, 2100.0]])
    sessions = build_sessions(stream, HELD_OUT, 1800, gt_windows=gt)
    assert [s for s in sessions if s['session_type'] == 'attack'] == []
    stable = [s for s in sessions if s['session_type'] == 'stable']
    assert len(plain) == 3
    assert [int(s['index'][0]) for s in stable] == [0, 36]


def test_study_a_sessions_without_gt_are_unchanged():
    times = [0, 60, 600, 660, 10000, 10060, 12000]
    stream = _timeline(times, ['benign', 'benign', 'scan', 'scan', 'scan', 'scan', 'benign'])
    sessions = build_sessions(stream, HELD_OUT, lookback_s=1800)
    assert [(s['session_type'], s['change_point'], list(map(int, s['index']))) for s in sessions] == [
        ('attack', 600.0, [0, 1, 2, 3]),
        ('attack', 10000.0, [4, 5]),
        ('stable', None, [6]),
    ]
    assert all('label' not in s for s in sessions)
    assert _delay_metrics(stream, np.zeros(7, dtype=bool), sessions)['detected_by_class'] == {}


@pytest.mark.parametrize('rule', ['margin', 'entropy'])
def test_novelty_scores_flat_softmax_is_more_novel_than_peaked(rule):
    probas = np.array([[0.98, 0.01, 0.01], [0.40, 0.35, 0.25]])
    split = ScoredSplit(
        probas=probas,
        p_values={},
        y_true=np.array(['a', 'a']),
        device=np.array(['d1', 'd1']),
        timestamp=np.array([0.0, 1.0]),
    )
    scores = novelty_scores(rule, split)
    assert scores[1] > scores[0]
