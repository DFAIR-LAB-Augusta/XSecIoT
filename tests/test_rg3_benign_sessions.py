from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from firce.experiments.rg3_manifest import ManifestError, load_manifest
from firce.experiments.scoring import ScoredSplit
from firce.experiments.study_a import build_sessions, evaluate_seed_sessions, summarize

T0 = 1_800_000_000.0
CHANGE = T0 + 3600.0


def _manifest(tmp_path, body):
    path = tmp_path / 'sessions.toml'
    path.write_text(f'schema = 1\ndata_root = "{tmp_path}"\n{body}')
    return path


def _entry(tag, day='', points=''):
    return f'''
[[session]]
tag = "{tag}"
split = "known_eval"
passive = "p-{tag}"
review = "r-{tag}"
{day}
{points}
'''


def test_manifest_reads_day_and_change_points(tmp_path):
    point = f'change_points = [{{unix = {CHANGE}, kind = "benign", note = "firmware update"}}]'
    manifest = load_manifest(_manifest(tmp_path, _entry('s1', 'day = "2027-01-15"', point)))
    entry = manifest.sessions[0]
    assert entry.day == '2027-01-15'
    assert entry.change_points[0].unix == CHANGE
    assert entry.change_points[0].kind == 'benign'
    assert entry.change_points[0].note == 'firmware update'
    assert entry.change_points[0].device is None


def test_real_manifest_still_loads_without_the_new_fields():
    manifest = load_manifest()
    assert all(s.day is None and s.change_points == () for s in manifest.sessions)


@pytest.mark.parametrize(
    'points',
    [
        'change_points = [{unix = 1.0, kind = "attack"}]',
        'change_points = [{unix = "soon", kind = "benign"}]',
        'change_points = [{unix = true, kind = "benign"}]',
        'change_points = [{kind = "benign"}]',
    ],
)
def test_invalid_change_point_rejected(tmp_path, points):
    with pytest.raises(ManifestError):
        load_manifest(_manifest(tmp_path, _entry('s1', points=points)))


def test_invalid_day_rejected(tmp_path):
    with pytest.raises(ManifestError):
        load_manifest(_manifest(tmp_path, _entry('s1', 'day = "yesterday"')))


def _stream(times, session='s1', device='d1'):
    n = len(times)
    return ScoredSplit(
        probas=np.full((n, 2), 0.5),
        p_values={'a': np.full(n, 0.5)},
        y_true=np.array(['benign'] * n),
        device=np.array([device] * n),
        timestamp=np.array(times, dtype=float),
        session_id=np.array([session] * n),
    )


def _points(device=None, tag='s1'):
    return pd.DataFrame({'tag': [tag], 'unix': [CHANGE], 'kind': ['benign'], 'device': [device], 'note': ['']})


def test_build_sessions_makes_a_benign_session_around_the_change_point():
    times = [CHANGE - 5000, CHANGE - 600, CHANGE, CHANGE + 600, CHANGE + 5000]
    sessions = build_sessions(_stream(times), ['scan'], 1800, change_points=_points('d1'))
    benign = [s for s in sessions if s['session_type'] == 'benign']
    assert len(benign) == 1
    assert benign[0]['change_point'] == CHANGE
    assert list(benign[0]['index']) == [1, 2, 3]
    stable = [s for s in sessions if s['session_type'] == 'stable']
    assert all(not (np.asarray(times)[s['index']] == CHANGE).any() for s in stable)


def test_session_wide_change_point_spans_every_device():
    stream = _stream([CHANGE - 60, CHANGE + 60])
    stream.device[:] = ['d1', 'd2']
    benign = [
        s for s in build_sessions(stream, ['scan'], 1800, change_points=_points()) if s['session_type'] == 'benign'
    ]
    assert len(benign) == 1
    assert benign[0]['device'] is None
    assert list(benign[0]['index']) == [0, 1]


def test_without_change_points_no_benign_sessions():
    sessions = build_sessions(_stream([CHANGE, CHANGE + 60]), ['scan'], 1800)
    assert {s['session_type'] for s in sessions} == {'stable'}


def _scored(times, flagged):
    n = len(times)
    probas = np.tile([0.9, 0.1], (n, 1))
    probas[flagged] = [0.5, 0.5]
    return ScoredSplit(
        probas=probas,
        p_values={'a': np.where(np.isin(np.arange(n), flagged), 0.0, 1.0), 'b': np.ones(n)},
        y_true=np.array(['a', 'b'] * (n // 2)),
        device=np.array(['d1'] * n),
        timestamp=np.array(times, dtype=float),
        session_id=np.array(['s1'] * n),
    )


def test_study_a_reports_benign_false_alerts_and_delay_and_day_std():
    times = [CHANGE - 1200 + 60 * i for i in range(40)]
    stream = _scored(times, flagged=[22, 23])
    val = _scored(times, flagged=[])
    rows, session_rows = evaluate_seed_sessions(
        val,
        stream,
        ['scan'],
        ['a', 'b'],
        fa_targets=[0.5],
        change_points=_points('d1'),
        session_days={'s1': '2027-01-15'},
    )
    row = next(r for r in rows if r['rule'] == 'confidence' and r['fa_mode'] == 'pooled')
    assert row['n_benign_sessions'] == 1
    assert row['n_benign_alerted'] == 1
    assert row['benign_fa_rate'] == pytest.approx(2 / 40)
    assert row['median_benign_delay_s'] == pytest.approx(120.0)
    assert {r['day'] for r in session_rows} == {'2027-01-15'}


def test_summarize_day_std_is_std_of_day_means():
    keys = {'rule': 'confidence', 'target_fa': 0.05, 'fa_mode': 'pooled'}
    pooled = {0: [{**keys, 'alert_burden': 0.2}], 1: [{**keys, 'alert_burden': 0.4}]}
    values = {
        (0, 's1', 'd1'): 0.1,
        (1, 's1', 'd1'): 0.3,
        (0, 's2', 'd1'): 0.3,
        (1, 's2', 'd1'): 0.5,
        (0, 's3', 'd2'): 0.8,
        (1, 's3', 'd2'): 0.8,
    }
    table = pd.DataFrame([
        {'seed': seed, 'session_id': sid, 'day': day, **keys, 'alert_burden': value}
        for (seed, sid, day), value in values.items()
    ])
    row = summarize(pooled, table).iloc[0]
    # day means: d1 = mean(0.1, 0.3, 0.3, 0.5) = 0.3, d2 = 0.8
    assert row['alert_burden_day_std'] == pytest.approx(np.std([0.3, 0.8], ddof=1))
    assert row['n_days'] == 2
    assert row['n_sessions'] == 3


def test_summarize_one_day_has_no_day_columns():
    keys = {'rule': 'confidence', 'target_fa': 0.05, 'fa_mode': 'pooled'}
    table = pd.DataFrame([{'seed': 0, 'session_id': 's1', 'day': 'd1', **keys, 'alert_burden': 0.1}])
    summary = summarize({0: [{**keys, 'alert_burden': 0.2}]}, table)
    assert 'n_days' not in summary.columns


def test_benign_window_excludes_held_out_flows_and_counts_them():
    times = [CHANGE - 1200 + 60 * i for i in range(40)]
    burst = [20, 21, 22, 23]
    y_true = np.array(['a'] * 40, dtype=object)
    y_true[burst] = 'scan'
    stream = replace(_scored(times, flagged=[22, 23]), y_true=y_true)
    val = _scored(times, flagged=[])
    sessions = build_sessions(stream, ['scan'], 1800, change_points=_points('d1'))
    benign = next(s for s in sessions if s['session_type'] == 'benign')
    assert benign['n_excluded_held_out'] == 4
    assert not set(benign['index']) & set(burst)
    rows, _ = evaluate_seed_sessions(
        val, stream, ['scan'], ['a', 'b'], fa_targets=[0.5], change_points=_points('d1'), session_days={}
    )
    row = next(r for r in rows if r['rule'] == 'confidence' and r['fa_mode'] == 'pooled')
    assert row['n_benign_excluded_held_out'] == 4
    assert row['benign_fa_rate'] == 0.0
