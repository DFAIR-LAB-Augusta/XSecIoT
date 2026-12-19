"""Tests for the RG3 session loader."""

import hashlib
import json

import pandas as pd
import pytest

from firce.classes import DEFAULT_HELD_OUT, KNOWN_CLASSES
from firce.experiments.rg3 import ADDED_COLUMNS, RG3_TIMESTAMP_FORMAT, RG3LoadError, load_rg3

TS = '2026-12-05T18:07:05+00:00'


def _row(label, src='1.1.1.1', dst='2.2.2.2', attempt_key=''):
    return dict(src_ip=src, dst_ip=dst, label=label, attempt_key=attempt_key, timestamp=TS)


def _load(tree):
    return load_rg3(tree.manifest, tree.devices)


def _edit_labels(tree, review, fn):
    path = tree.labels_csv(review)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    fn(df)
    df.to_csv(path, index=False)


def test_load_maps_labels_and_columns(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'tr', 'split': 'train'}])
    result = _load(tree)
    frame = result.frames['train']
    assert list(frame.columns)[-len(ADDED_COLUMNS) :] == list(ADDED_COLUMNS)
    assert list(frame.columns) == [*pd.read_csv(tree.flow_csv('tr')).columns, *ADDED_COLUMNS]
    assert list(frame['Label']) == ['Benign', 'HTTP_Flood', 'Slowloris']
    assert list(frame['device_id']) == ['camA', 'gateway', 'camA']
    assert set(frame['session_id']) == {'tr'}
    assert result.report.dropped == {'tr': {'ambiguous': 1}}
    assert list(frame['timestamp']) == [
        '2026-12-05 18:07:05.770812',
        '2026-12-05 18:07:06.000000',
        '2026-12-05 18:07:07.500000',
    ]
    pd.to_datetime(frame['timestamp'], format=RG3_TIMESTAMP_FORMAT)


def test_drop_rules_and_report(tmp_path, rg3_tree):
    rows = [
        _row('background'),
        _row('review:arp_window_victim'),
        _row('unattributed_attacker'),
        _row('Config_Tamper_Foo'),
        _row('ambiguous'),
        _row('ambiguous'),
        _row('UDP_Flood'),
    ]
    tree = rg3_tree(tmp_path, [{'tag': 'tr', 'rows': rows}])
    result = _load(tree)
    assert result.report.dropped['tr'] == {
        'review:arp_window_victim': 1,
        'unattributed_attacker': 1,
        'Config_Tamper_Foo': 1,
        'ambiguous': 2,
    }
    assert list(result.frames['train']['Label']) == ['Benign', 'UDP_Flood']
    assert 'dropped in tr: Config_Tamper_Foo=1' in result.format_report()[0]


def test_counts_absent_pending_and_empty_splits(tmp_path, rg3_tree):
    tree = rg3_tree(
        tmp_path,
        [
            {'tag': 'tr', 'split': 'train'},
            {'tag': 'ev', 'split': 'heldout_eval', 'rows': [_row('HULK_HTTP_Flood')]},
            {'tag': 'later', 'split': 'pending', 'provisional': True},
        ],
    )
    result = _load(tree)
    report = result.report
    assert report.class_counts['train'] == {'Benign': 1, 'HTTP_Flood': 1, 'Slowloris': 1}
    assert report.class_counts['heldout_eval'] == {'HULK_HTTP_Flood': 1}
    assert report.class_counts['calibration'] == {}
    assert report.pending_tags == ('later',)
    assert report.provisional_tags == ('later',)
    expected = {c for c in (*KNOWN_CLASSES, *DEFAULT_HELD_OUT)} - {
        'Benign',
        'HTTP_Flood',
        'Slowloris',
        'HULK_HTTP_Flood',
    }
    assert set(report.absent_classes) == expected
    assert list(result.frames['calibration'].columns) == list(result.frames['train'].columns)
    assert len(result.frames['known_eval']) == 0


def test_unlisted_session_never_opened(tmp_path, rg3_tree, monkeypatch):
    tree = rg3_tree(tmp_path, [{'tag': 'tr'}])
    stray = tree.root / 'sessions' / 'stray-session'
    stray_flows = stray / 'flows'
    stray_flows.mkdir(parents=True)
    stray_csv = stray_flows / 'x_flow.csv'
    stray_csv.write_text('a\n1\n')
    (stray_flows / 'sha256.json').write_text(
        json.dumps({'pcap': 'x', 'csv': hashlib.sha256(stray_csv.read_bytes()).hexdigest()})
    )
    opened = []
    real_read_csv = pd.read_csv

    def spy(path, *args, **kwargs):
        opened.append(str(path))
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, 'read_csv', spy)
    _load(tree)
    assert opened
    assert not any(str(stray) in p for p in opened)


def test_summary_missing_hash_rejected(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'tr'}])
    tree.summary_json('20261205T000000Z-tr').write_text(json.dumps({'inputs': {}}))
    with pytest.raises(RG3LoadError, match=r'20261205T000000Z-tr.*inputs\.flow_csv\.sha256'):
        _load(tree)


def test_nothing_written_under_data_root(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'tr'}])
    before = sorted(p.relative_to(tree.root).as_posix() for p in tree.root.rglob('*'))
    _load(tree)
    assert sorted(p.relative_to(tree.root).as_posix() for p in tree.root.rglob('*')) == before


def test_row_count_mismatch(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'tr'}])
    path = tree.labels_csv('20261205T000000Z-tr')
    path.write_text(path.read_text().rsplit('\n', 2)[0] + '\n')
    with pytest.raises(RG3LoadError, match='rows'):
        _load(tree)


@pytest.mark.parametrize('column', ['src_ip', 'src_port', 'dst_ip', 'dst_port', 'protocol', 'timestamp'])
def test_key_column_mismatch(tmp_path, rg3_tree, column):
    tree = rg3_tree(tmp_path, [{'tag': 'tr'}])
    _edit_labels(tree, '20261205T000000Z-tr', lambda df: df.__setitem__(column, df[column].where(df.index != 1, 'zzz')))
    with pytest.raises(RG3LoadError, match=rf'{column} differs at flow_row 1'):
        _load(tree)


def test_review_hash_mismatch(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'tr'}])
    path = tree.summary_json('20261205T000000Z-tr')
    path.write_text(json.dumps({'inputs': {'flow_csv': {'sha256': 'deadbeef'}}}))
    with pytest.raises(RG3LoadError, match='deadbeef'):
        _load(tree)


def test_missing_review_folder(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'tr'}])
    (tree.root / 'review' / '20261205T000000Z-tr' / 'flow_labels.csv').unlink()
    (tree.root / 'review' / '20261205T000000Z-tr' / 'summary.json').unlink()
    (tree.root / 'review' / '20261205T000000Z-tr').rmdir()
    with pytest.raises(RG3LoadError, match='not found'):
        _load(tree)


def test_named_review_must_be_newest(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'known-train-03'}])
    (tree.root / 'review' / '20261206T000000Z-known-train-03-r2').mkdir()
    (tree.root / 'review' / '20271206T000000Z-known-train-030').mkdir()
    with pytest.raises(RG3LoadError, match='newest'):
        _load(tree)


def test_similar_tag_is_not_a_newer_review(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'known-train-03'}])
    (tree.root / 'review' / '20271206T000000Z-known-train-030').mkdir()
    assert len(_load(tree).frames['train']) == 3


@pytest.mark.parametrize('split', ['train', 'calibration'])
def test_held_out_class_in_training_session(tmp_path, rg3_tree, split):
    tree = rg3_tree(tmp_path, [{'tag': 'tr', 'split': split, 'rows': [_row('HTTP_Fuzz')]}])
    with pytest.raises(RG3LoadError, match='held-out'):
        _load(tree)


def test_quarantine_to_held_out_class_in_training_session(tmp_path, rg3_tree):
    row = _row('quarantine:no_service', attempt_key='s:HTTP_Fuzz:1')
    tree = rg3_tree(tmp_path, [{'tag': 'tr', 'rows': [row]}])
    with pytest.raises(RG3LoadError, match='held-out'):
        _load(tree)


def test_quarantine_row_is_kept_with_attempt_class(tmp_path, rg3_tree):
    row = _row('quarantine:no_service', attempt_key='tr:HTTP_Flood:1')
    tree = rg3_tree(tmp_path, [{'tag': 'tr', 'rows': [row]}])
    result = _load(tree)
    assert list(result.frames['train']['Label']) == ['HTTP_Flood']
    assert result.report.dropped == {'tr': {}}


def test_unknown_label_outside_vocabulary(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'tr', 'rows': [_row('Made_Up_Attack')]}])
    with pytest.raises(RG3LoadError, match='vocabulary'):
        _load(tree)


def test_provenance_marks_supported_and_quarantine_rows(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'tr', 'split': 'train'}])
    frame = _load(tree).frames['train']
    assert list(frame['provenance']) == ['supported', 'supported', 'quarantine:no_service']
    assert list(frame['Label']) == ['Benign', 'HTTP_Flood', 'Slowloris']


def _gt(device='camA', label='HULK_HTTP_Flood', attempt=1, start=1000.0, end=1060.0):
    return dict(device=device, label=label, attempt=attempt, start_unix=start, end_unix=end)


def test_gt_read_from_active_folder_for_stream_sessions(tmp_path, rg3_tree):
    gt = [_gt(), _gt(label='ARP_Spoof_Bidirectional_MITM', attempt=2), _gt(device='ghost', attempt=3)]
    tree = rg3_tree(
        tmp_path,
        [
            {'tag': 'tr', 'split': 'train'},
            {'tag': 'ev', 'split': 'heldout_eval', 'rows': [_row('HULK_HTTP_Flood', '192.168.30.10', '8.8.8.8')]},
        ],
    )
    # rg3_tree writes an empty GT file; replace it with attempts
    (log,) = (tree.root / 'active').glob('*-ev/logs/*_GT.csv')
    pd.DataFrame([dict(session_id='ev', target_ip='x', **g) for g in gt]).to_csv(log, index=False)
    result = _load(tree)
    assert list(result.gt.columns) == ['tag', 'device', 'label', 'attempt', 'start_unix', 'end_unix']
    assert set(result.gt['tag']) == {'ev'}
    assert len(result.gt) == 3
    assert result.report.gt_attempts == {'ev': 3}
    assert result.report.unmatched_gt == {'ev': {'ghost': 1}}
    assert 'held-out GT attempts in ev: 3' in result.format_report()
    assert 'GT' not in ''.join(result.frames['heldout_eval'].columns)


def test_train_sessions_need_no_active_folder(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'tr', 'split': 'train'}])
    assert not (tree.root / 'active').exists()
    result = _load(tree)
    assert result.gt.empty
    assert result.report.gt_attempts == {}


def test_stream_session_without_unique_active_folder(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'ev', 'split': 'heldout_eval', 'rows': [_row('HULK_HTTP_Flood')]}])
    for folder in (tree.root / 'active').iterdir():
        for child in sorted(folder.rglob('*'), reverse=True):
            child.unlink() if child.is_file() else child.rmdir()
        folder.rmdir()
    with pytest.raises(RG3LoadError, match='active folder'):
        _load(tree)
    (tree.root / 'active' / '20261201T000000Z-ev' / 'logs').mkdir(parents=True)
    (tree.root / 'active' / '20261202T000000Z-ev').mkdir()
    with pytest.raises(RG3LoadError, match='found 2'):
        _load(tree)


def test_stream_session_without_gt_file_names_session_and_file(tmp_path, rg3_tree):
    tree = rg3_tree(tmp_path, [{'tag': 'ev', 'split': 'heldout_eval', 'rows': [_row('HULK_HTTP_Flood')]}])
    (log,) = (tree.root / 'active').glob('*-ev/logs/*_GT.csv')
    log.unlink()
    with pytest.raises(RG3LoadError, match=r'ev: no \*_GT\.csv'):
        _load(tree)
