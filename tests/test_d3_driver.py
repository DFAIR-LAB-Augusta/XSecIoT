"""Tests for the Direction 3 experiment driver and its command line (issue #181)."""

import json
import subprocess
import sys

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from firce.novelty.decision_rules import NOVELTY_RULES
from firce.novelty.thresholds import DEFAULT_FA_TARGETS, FA_MODES

LABELS = ['Benign', 'TCPAttack', 'UDPAttack', 'HTTPAttack']
FEATURES = ['flow_duration', 'tot_fwd_pkts', 'tot_bwd_pkts', 'totlen_fwd_pkts', 'totlen_bwd_pkts', 'flow_pkts_s']

KEYS = ('rule', 'target_fa', 'fa_mode')


def _make_csv(path, devices=3, n=600, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for device in range(devices):
        labels = rng.choice(LABELS, size=n, p=[0.4, 0.25, 0.25, 0.1])
        shift = np.array([LABELS.index(label) for label in labels], dtype=float)
        minutes = np.sort(rng.integers(0, 12 * 60, size=n))
        stamps = pd.to_datetime('2024-08-13') + pd.to_timedelta(minutes, unit='m')
        frame = pd.DataFrame({
            'device_id': device,
            'session_id': np.arange(n) + device * n,
            'src_ip': '10.0.0.1',
            'dst_ip': '10.0.0.2',
            'src_port': rng.integers(1024, 65535, size=n),
            'dst_port': rng.integers(1, 1024, size=n),
            'protocol': rng.integers(0, 2, size=n),
            'timestamp': stamps.strftime('%d-%m-%Y %H:%M'),
        })
        for i, name in enumerate(FEATURES):
            frame[name] = rng.random(n) * 10 + shift * (3 + i)
        frame['Label'] = labels
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)


@pytest.fixture(scope='module')
def run_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('d3_driver')
    csv = tmp / 'flows.csv'
    _make_csv(csv)
    printed = _cli(tmp, csv, ['--seeds', '0', '1', '--studyBExplainer', 'both'], 'out')
    return tmp, tmp / 'out' / 'dfair', printed


def _cli(tmp, csv, extra, out):
    result = subprocess.run(
        [
            sys.executable,
            '-m',
            'firce.experiments',
            '--preset',
            'dfair',
            '--dataPath',
            str(csv),
            '--out',
            str(tmp / out),
            '--studyB',
            '--studyBSamples',
            '3',
            '--studyC',
            '--modelVariant',
            'knn',
            *extra,
        ],
        cwd=tmp,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout.strip().splitlines()[-1]


def _run(run_dir):
    tmp, root, printed = run_dir
    (path,) = [p for p in root.iterdir() if p.is_dir()]
    assert str(path) == printed
    return path


def test_d3_driver_writes_results_layout(run_dir):
    path = _run(run_dir)
    for seed in (0, 1):
        for name in ('metrics.json', 'scores.parquet', 'study_b.json', 'study_c.jsonl'):
            assert (path / f'seed_{seed}' / name).is_file()
    summary = pd.read_csv(path / 'summary.csv')
    assert len(summary) == len(NOVELTY_RULES) * len(DEFAULT_FA_TARGETS) * len(FA_MODES) == 45
    assert set(summary['n_seeds']) == {2}


def test_d3_driver_writes_no_session_outputs(run_dir):
    path = _run(run_dir)
    assert not (path / 'per_session.csv').exists()
    columns = set(pd.read_csv(path / 'summary.csv').columns)
    assert not {c for c in columns if c.endswith('_session_std')} | ({'n_sessions'} & columns)
    metrics = [m for m in json.loads((path / 'seed_0' / 'metrics.json').read_text())[0] if m not in KEYS]
    scalar = [
        m
        for m in metrics
        if not isinstance(json.loads((path / 'seed_0' / 'metrics.json').read_text())[0][m], dict | list | str)
    ]
    expected = {*KEYS, 'n_seeds'} | {f'{m}_{stat}' for m in scalar for stat in ('mean', 'std', 'min', 'max', 'n')}
    assert columns == expected


def test_d3_driver_config_records_arguments(run_dir):
    config = json.loads((_run(run_dir) / 'config.json').read_text())
    assert config['seeds'] == [0, 1]
    assert config['model_variant'] == 'knn'
    assert config['fa_modes'] == list(FA_MODES)
    assert set(config['fa_excluded_classes']) == {'0', '1'}
    assert config['study_b'] is True
    assert config['study_c'] is True
    assert config['study_b_samples'] == 3
    assert config['study_b_explainer'] == 'both'
    assert config['study_b_noise_scales'] == [0.05, 0.1, 0.25]
    assert config['git_sha']
    assert set(config['val_strategy']) == {'0', '1'}
    assert set(config['val_strategy'].values()) <= {'block', 'stratified'}


def test_d3_driver_config_records_first_flow_change_point_source(run_dir):
    config = json.loads((_run(run_dir) / 'config.json').read_text())
    assert config['change_point_source'] == {'0': 'first_flow', '1': 'first_flow'}


def test_d3_driver_study_outputs(run_dir):
    path = _run(run_dir)
    study_b = json.loads((path / 'seed_0' / 'study_b.json').read_text())
    assert set(study_b) == {'shap', 'lime'}
    for groups in study_b.values():
        for group in ('known', 'unknown'):
            assert {'latency_mean_seconds', 'faithfulness_fraction', 'faithfulness_k', 'n_explained'} <= set(
                groups[group]
            )
            for scale in ('0.05', '0.1', '0.25'):
                assert {f'noise_faithfulness_{scale}_{k}' for k in ('fraction', 'mean_diff', 'n')} <= set(groups[group])
            assert groups[group]['noise_reference'] == 'train'
            assert 0 < groups[group]['noise_reference_n'] <= 5000
    n_unknown = study_b['shap']['unknown']['n_explained']
    assert 1 <= n_unknown <= 3
    reports = [json.loads(line) for line in (path / 'seed_0' / 'study_c.jsonl').read_text().splitlines()]
    assert len(reports) == n_unknown
    assert all(report['template_report']['summary'] for report in reports)
    assert all(report['llm_report'] is None for report in reports)


def test_d3_driver_lime_only_still_feeds_study_c(run_dir):
    tmp, _, _ = run_dir
    printed = _cli(tmp, tmp / 'flows.csv', ['--seeds', '0', '--studyBExplainer', 'lime'], 'out_lime')
    seed_dir = Path(printed) / 'seed_0'
    study_b = json.loads((seed_dir / 'study_b.json').read_text())
    assert set(study_b) == {'lime'}
    reports = (seed_dir / 'study_c.jsonl').read_text().splitlines()
    assert 1 <= len(reports) <= 3


def test_d3_driver_class_names_match_p_value_keys(run_dir):
    from firce.experiments.driver import class_names_of
    from firce.experiments.presets import PRESETS
    from firce.experiments.scoring import build_runtime, score_frame
    from firce.experiments.split import split_device_time_blocks

    tmp, _, _ = run_dir
    preset = PRESETS['dfair']
    data = pd.read_csv(tmp / 'flows.csv')
    split = split_device_time_blocks(data, preset, 0)
    runtime = build_runtime(split.train, preset, tmp / 'names_work', 0, 'dt')
    scored = score_frame(runtime, split.val, preset)
    assert set(class_names_of(runtime)) == set(scored.p_values)
    assert scored.features.shape[0] == len(split.val)


def test_d3_driver_scores_reports_without_timing(run_dir):
    seed_dir = _run(run_dir) / 'seed_0'
    rows = [json.loads(line) for line in (seed_dir / 'study_c.jsonl').read_text().splitlines()]
    assert rows
    for row in rows:
        template = row['scores']['template']
        assert template['cls'] != 'not_claimed'
        assert template['novelty_call_correct'] is not None
        assert template['timing'] is None
        assert row['scores']['llm'] is None
    summary = json.loads((seed_dir / 'study_c_summary.json').read_text())
    assert summary['llm'] is None
    assert summary['template']['n_rows'] == len(rows)
    assert summary['template']['n_attempt_matched'] == 0
    assert summary['template']['timing'] is None
    assert sum(summary['template']['cls'].values()) == len(rows)
    assert summary['template']['novelty_call_accuracy'] is not None


def _in_process_args(run_dir, out_name):
    import dataclasses

    from firce.experiments.presets import PRESETS

    tmp, _, _ = run_dir
    preset = dataclasses.replace(PRESETS['dfair'], path=tmp / 'flows.csv', protected_root=None)
    return preset, tmp / out_name


def test_run_experiment_template_backend_populates_llm_report(run_dir):
    from firce.experiments.driver import ExperimentOptions, run_experiment

    preset, out = _in_process_args(run_dir, 'out_template')
    path = run_experiment(
        preset,
        [0],
        out,
        ExperimentOptions(
            model_variant='knn', study_b=True, study_c=True, study_b_samples=3, llm_backend_type='template'
        ),
    )
    rows = [json.loads(line) for line in (path / 'seed_0' / 'study_c.jsonl').read_text().splitlines()]
    assert rows
    assert all(row['llm_report']['summary'] for row in rows)


def test_run_experiment_two_strategies_reports_model_consistency(run_dir, monkeypatch):
    from firce.experiments.driver import ExperimentOptions, run_experiment

    class Backend:
        tokenizer = None
        model = None

        def generate(self, prompt, max_new_tokens=128):
            answer = {
                'summary': 'Odd flow.',
                'suggested_label': 'odd',
                'nearest_class': 'Benign',
                'novelty_call': 'known',
            }
            return json.dumps(answer)

    monkeypatch.setattr(
        'firce.novelty.llm_models.get_model',
        lambda name: type('Entry', (), {'hub_id': 'x', 'revision': '', 'dtype': 'f'})(),
    )
    preset, out = _in_process_args(run_dir, 'out_consistency')
    path = run_experiment(
        preset,
        [0],
        out,
        ExperimentOptions(
            model_variant='knn',
            study_b=True,
            study_c=True,
            study_b_samples=3,
            llm_models=['m1'],
            llm_strategies=['zero_shot', 'cot'],
            llm_loader=lambda name: Backend(),
        ),
    )
    summary = json.loads((path / 'seed_0' / 'study_c_summary.json').read_text())
    assert set(summary['llm']) == {'m1:zero_shot', 'm1:cot'}
    assert summary['consistency']['m1'] is not None


def test_train_noise_reference_caps_a_large_train_split_at_5000_rows(monkeypatch):
    from firce.experiments import driver

    seen = []

    def fake_score_frame(runtime, frame, preset):
        seen.append(frame)
        return type('Scored', (), {'features': frame[FEATURES].to_numpy()})()

    monkeypatch.setattr(driver, 'score_frame', fake_score_frame)
    rng = np.random.default_rng(0)
    train = pd.DataFrame(rng.random((6000, len(FEATURES))), columns=FEATURES).assign(provenance='supported')
    first = driver._train_noise_reference(None, train, None, seed=3)
    again = driver._train_noise_reference(None, train, None, seed=3)
    assert first.shape == (driver.NOISE_REFERENCE_MAX_ROWS, len(FEATURES))
    assert 'provenance' not in seen[0].columns
    assert np.array_equal(first, again)
    small = driver._train_noise_reference(None, train.iloc[:100], None, seed=3)
    assert small.shape[0] == 100
