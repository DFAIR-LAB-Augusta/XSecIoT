"""Tests for the rg3 preset, session splitter and driver wiring (issue #203)."""

import dataclasses
import json
import re
import subprocess
import sys

import pandas as pd
import pytest

from firce.experiments.__main__ import build_parser
from firce.experiments.driver import ExperimentOptions, run_experiment
from firce.experiments.presets import PRESETS, REPO_ROOT
from firce.experiments.rg3 import GT_COLUMNS, RG3_TIMESTAMP_FORMAT, split_rg3_sessions


def _rows(labels, start_minute=0, bare_first=False):
    rows = []
    for i, label in enumerate(labels):
        stamp = f'2026-12-05T18:{start_minute + i // 60:02d}:{i % 60:02d}.{i:06d}+00:00'
        if bare_first and i == 0:
            stamp = f'2026-12-05T18:{start_minute:02d}:00+00:00'
        rows.append(dict(src_ip='192.168.30.10', dst_ip='8.8.8.8', label=label, timestamp=stamp))
    return rows


def _write_manifest(path, tree, sessions):
    lines = ['schema = 1', f'data_root = "{tree.root}"']
    for spec in sessions:
        lines += [
            '[[session]]',
            f'tag = "{spec["tag"]}"',
            f'split = "{spec["split"]}"',
            f'passive = "p-{spec["tag"]}"',
            f'review = "20261205T000000Z-{spec["tag"]}"',
        ]
        if spec.get('provisional'):
            lines.append('provisional = true')
        if spec.get('day'):
            lines.append(f'day = "{spec["day"]}"')
        for unix in spec.get('benign_change_points', ()):
            lines.append(f'change_points = [{{unix = {unix}, kind = "benign", note = "firmware update"}}]')
    path.write_text('\n'.join(lines) + '\n')


@pytest.fixture
def rg3_setup(tmp_path, rg3_tree):
    mix = ['Benign', 'TCP_SYN_Flood'] * 30
    sessions = [
        {'tag': 'tr', 'split': 'train', 'rows': _rows(mix, 0, bare_first=True)},
        {'tag': 'cal', 'split': 'calibration', 'rows': _rows(mix, 10), 'provisional': True},
        {'tag': 'ke', 'split': 'known_eval', 'rows': _rows(['Benign'] * 20, 20)},
        {
            'tag': 'he',
            'split': 'heldout_eval',
            'rows': _rows(['HULK_HTTP_Flood'] * 20, 30),
            'gt': [
                dict(device='camA', label='HULK_HTTP_Flood', attempt=1, start_unix=1796495400.0, end_unix=1796495430.0)
            ],
        },
    ]
    tree = rg3_tree(tmp_path / 'data', sessions)
    manifest = tmp_path / 'sessions.toml'
    _write_manifest(manifest, tree, sessions)
    preset = PRESETS['rg3']
    return tree, manifest, dataclasses.replace(preset, path=str(manifest))


@pytest.fixture
def rg3_two_session_setup(tmp_path, rg3_tree, request):
    extra = getattr(request, 'param', {})
    mix = ['Benign', 'TCP_SYN_Flood'] * 30
    stream_mix = ['Benign', 'HULK_HTTP_Flood'] * 10
    sessions = [
        {'tag': 'tr', 'split': 'train', 'rows': _rows(mix, 0, bare_first=True)},
        {'tag': 'cal', 'split': 'calibration', 'rows': _rows(mix, 10), 'provisional': True},
        {
            'tag': 'he1',
            'split': 'heldout_eval',
            'rows': _rows(stream_mix, 30),
            **extra,
            'gt': [
                dict(device='camA', label='HULK_HTTP_Flood', attempt=1, start_unix=1796495400.0, end_unix=1796495430.0)
            ],
        },
        {
            'tag': 'he2',
            'split': 'heldout_eval',
            'rows': _rows(stream_mix, 40),
            'gt': [
                dict(device='camA', label='HULK_HTTP_Flood', attempt=1, start_unix=1796496000.0, end_unix=1796496030.0)
            ],
        },
    ]
    tree = rg3_tree(tmp_path / 'data', sessions)
    manifest = tmp_path / 'sessions.toml'
    _write_manifest(manifest, tree, sessions)
    return dataclasses.replace(PRESETS['rg3'], path=str(manifest))


@pytest.mark.parametrize(
    'rg3_two_session_setup', [{'day': '2027-01-15', 'benign_change_points': [1796495410.0]}], indirect=True
)
def test_run_experiment_study_b_with_manifest_day_and_benign_change_point(tmp_path, rg3_two_session_setup):
    options = ExperimentOptions(model_variant='knn', study_b=True, study_b_samples=3)
    run_dir = run_experiment(rg3_two_session_setup, [0, 1], tmp_path / 'out', options)
    summary = json.loads((run_dir / 'study_b_summary.json').read_text())
    stats = [stat for groups in summary['shap'].values() for stat in groups.values()]
    assert stats
    assert all({'min', 'max'} <= set(stat) for stat in stats)
    per_session = pd.read_csv(run_dir / 'per_session.csv')
    assert set(per_session.loc[per_session['session_id'] == 'he1', 'day']) == {'2027-01-15'}
    pooled = json.loads((run_dir / 'seed_0' / 'metrics.json').read_text())
    assert all('n_benign_sessions' in row for row in pooled)
    assert any(row['n_benign_sessions'] >= 1 for row in pooled)


def test_run_experiment_two_sessions_writes_per_session(tmp_path, rg3_two_session_setup):
    run_dir = run_experiment(rg3_two_session_setup, [0, 1], tmp_path / 'out', ExperimentOptions())
    per_session = pd.read_csv(run_dir / 'per_session.csv')
    assert list(per_session.columns[:5]) == ['seed', 'session_id', 'rule', 'target_fa', 'fa_mode']
    assert {'stream_known_fa', 'unknown_recall', 'auroc', 'alert_burden', 'median_delay_s'} <= set(per_session.columns)
    assert set(per_session['session_id']) == {'he1', 'he2'}
    assert set(per_session['seed']) == {0, 1}
    summary = pd.read_csv(run_dir / 'summary.csv')
    assert (summary['n_sessions'] == 2).all()
    assert summary['unknown_recall_session_std'].notna().all()
    assert summary['alert_burden_session_std'].notna().all()
    assert 'unknown_recall_std' in summary.columns


def test_preset_registered_and_defaults():
    preset = PRESETS['rg3']
    assert preset.timestamp_format == RG3_TIMESTAMP_FORMAT
    assert 'rg3' in build_parser().parse_args(['--preset', 'rg3']).preset
    assert PRESETS['dfair'].loader is None
    assert PRESETS['dfair'].splitter is None


def test_splitter_maps_sessions(rg3_setup):
    _, _, preset = rg3_setup
    data = preset.loader(preset).data
    split = preset.splitter(data, preset, 0)
    assert split.val_strategy == 'session'
    assert set(split.train['session_id']) == {'tr'}
    assert set(split.val['session_id']) == {'cal'}
    assert set(split.stream['session_id']) == {'ke', 'he'}
    assert set(split.stream['Label']) == {'Benign', 'HULK_HTTP_Flood'}
    assert list(split.gt_windows['tag']) == ['he']
    for frame in (split.train, split.val, split.stream):
        assert not set(GT_COLUMNS) & set(frame.columns)


def test_splitter_without_stream_sessions_has_no_gt_windows(tmp_path, rg3_tree):
    mix = ['Benign', 'TCP_SYN_Flood'] * 30
    sessions = [
        {'tag': 'tr', 'split': 'train', 'rows': _rows(mix, 0, bare_first=True)},
        {'tag': 'cal', 'split': 'calibration', 'rows': _rows(mix, 10)},
    ]
    tree = rg3_tree(tmp_path / 'data', sessions)
    manifest = tmp_path / 'sessions.toml'
    _write_manifest(manifest, tree, sessions)
    preset = dataclasses.replace(PRESETS['rg3'], path=str(manifest))
    data = preset.loader(preset).data
    assert preset.splitter(data, preset, 0).gt_windows is None


def test_run_experiment_without_gt_windows_records_first_flow(tmp_path, rg3_setup):
    _, _, preset = rg3_setup

    def splitter(data, preset, seed):
        return dataclasses.replace(split_rg3_sessions(data, preset, seed), gt_windows=None)

    run_dir = run_experiment(dataclasses.replace(preset, splitter=splitter), [0], tmp_path / 'out', ExperimentOptions())
    assert json.loads((run_dir / 'config.json').read_text())['change_point_source'] == {'0': 'first_flow'}


def test_run_experiment_records_change_point_source_per_seed(tmp_path, rg3_setup):
    _, _, preset = rg3_setup

    def splitter(data, preset, seed):
        split = split_rg3_sessions(data, preset, seed)
        return split if seed == 0 else dataclasses.replace(split, gt_windows=None)

    run_dir = run_experiment(
        dataclasses.replace(preset, splitter=splitter), [0, 1], tmp_path / 'out', ExperimentOptions()
    )
    config = json.loads((run_dir / 'config.json').read_text())
    assert config['change_point_source'] == {'0': 'gt_log', '1': 'first_flow'}


def test_run_experiment_one_seed(tmp_path, rg3_setup):
    _, _, preset = rg3_setup
    run_dir = run_experiment(preset, [0], tmp_path / 'out', ExperimentOptions())
    config = json.loads((run_dir / 'config.json').read_text())
    assert config['provisional'] is True
    assert config['provisional_sessions'] == ['cal']
    assert config['loader_report']['provisional_tags'] == ['cal']
    assert isinstance(config['peak_rss_kb'], int | float)
    assert config['peak_rss_kb'] > 0
    assert config['val_strategy'] == {'0': 'session'}
    assert config['change_point_source'] == {'0': 'gt_log'}
    assert config['loader_report']['gt_attempts'] == {'he': 1}
    assert (run_dir / 'summary.csv').stat().st_size > 0


def test_out_root_inside_data_root_rejected(rg3_setup):
    tree, _, preset = rg3_setup
    out = tree.root / 'results'
    with pytest.raises(ValueError, match='protected data root'):
        run_experiment(preset, [0], out, ExperimentOptions())
    assert not out.exists()


def test_cli_warns_and_prints_report(tmp_path, rg3_setup):
    _, manifest, _ = rg3_setup
    result = subprocess.run(
        [
            sys.executable,
            '-m',
            'firce.experiments',
            '--preset',
            'rg3',
            '--dataPath',
            str(manifest),
            '--seeds',
            '0',
            '--out',
            str(tmp_path / 'out'),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert 'provisional' in result.stderr.lower()
    assert 'absent classes:' in result.stderr
    assert re.search(r'peak RSS \d+ kB', result.stderr)
    assert (tmp_path / 'out' / 'rg3').is_dir()


def test_study_c_matches_flagged_flows_to_gt_attempt(tmp_path, rg3_tree):
    from firce.experiments.study_bc import match_attempt_span
    from firce.novelty.report_scoring import extract_claims, score_claims

    blocks = ['Benign'] * 300 + ['TCP_SYN_Flood'] * 300
    noisy = [('TCP_SYN_Flood' if i % 5 == 0 else 'Benign') if i < 300 else 'TCP_SYN_Flood' for i in range(600)]
    sessions = [
        {'tag': 'tr', 'split': 'train', 'rows': _rows(blocks, 0, bare_first=True)},
        {'tag': 'cal', 'split': 'calibration', 'rows': _rows(noisy, 20)},
        {
            'tag': 'he',
            'split': 'heldout_eval',
            'rows': _rows(['HULK_HTTP_Flood'] * 20, 30),
            'gt': [
                dict(device='camA', label='HULK_HTTP_Flood', attempt=1, start_unix=1796495400.0, end_unix=1796495430.0)
            ],
        },
    ]
    tree = rg3_tree(tmp_path / 'data', sessions)
    manifest = tmp_path / 'sessions.toml'
    _write_manifest(manifest, tree, sessions)

    def splitter(data, preset, seed):
        split = split_rg3_sessions(data, preset, seed)
        stream = split.stream.copy()
        stream['device_id'] = 'camA'
        stream['flow_duration'] = 299.5
        return dataclasses.replace(split, stream=stream)

    preset = dataclasses.replace(PRESETS['rg3'], path=str(manifest), splitter=splitter)
    run_dir = run_experiment(preset, [0], tmp_path / 'out', ExperimentOptions(model_variant='knn', study_c=True))
    seed_dir = run_dir / 'seed_0'
    summary = json.loads((seed_dir / 'study_c_summary.json').read_text())
    assert summary['template']['n_attempt_matched'] >= 1
    assert summary['template']['timing'] is not None
    rows = [json.loads(line) for line in (seed_dir / 'study_c.jsonl').read_text().splitlines()]
    assert all(row['scores']['template']['timing'] is not None for row in rows)

    gt = pd.DataFrame([
        dict(
            tag='he', device='camA', label='HULK_HTTP_Flood', attempt=1, start_unix=1796495400.0, end_unix=1796495430.0
        )
    ])
    span = match_attempt_span(gt, 'he', 'camA', 1796495410.0)
    assert span == (1796495400.0, 1796495430.0)
    assert match_attempt_span(gt, 'he', 'camA', 1796495399.0) is None
    assert match_attempt_span(gt, 'he', 'camB', 1796495410.0) is None
    assert match_attempt_span(gt, 'other', 'camA', 1796495410.0) is None
    truth = dict(true_label='HULK_HTTP_Flood', device='camA', attempt_span=span, gt_available=True)
    inside = extract_claims('Attack at 1796495410', ['HULK_HTTP_Flood'], ['camA'])
    outside = extract_claims('Attack at 1796495500', ['HULK_HTTP_Flood'], ['camA'])
    assert score_claims(inside, truth, ['HULK_HTTP_Flood'])['timing'] == 'correct'
    assert score_claims(outside, truth, ['HULK_HTTP_Flood'])['timing'] == 'incorrect'
