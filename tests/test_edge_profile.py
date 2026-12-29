import ast
import json

from pathlib import Path

import pytest

from firce import edge_profile
from firce.edge_profile import STAGES, main

FIXTURE = Path(__file__).parent / 'fixtures' / 'edge_flows.csv'
FIRCE_FLAGS = ['--modelVariant', 'dt', '--ceType', 'ice', '--chunk_size', '40', '--useCircularLogger']


def _run(tmp_path: Path, *extra: str, firce_flags: list[str] = FIRCE_FLAGS) -> dict:
    out = tmp_path / 'edge.json'
    argv = [str(FIXTURE), str(FIXTURE), '--out', str(out), '--deviceRamMb', '1024', *extra, '--', *firce_flags]
    assert main(argv) == 0
    return json.loads(out.read_text())


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_report_times_every_stage_of_the_real_runtime(tmp_path, in_tmp, monkeypatch):
    calls = []
    real = edge_profile.process_chunk
    monkeypatch.setattr(
        edge_profile, 'process_chunk', lambda runtime, chunk, num: (calls.append(num), real(runtime, chunk, num))[1]
    )

    result = _run(tmp_path)

    assert calls == [0, 1, 2, 3]
    assert result['chunks_processed'] == 4
    assert result['flows_processed'] == 150
    assert set(result['stage_seconds_total']) == set(STAGES)
    for stage in ('ingest', 'features', 'inference', 'drift'):
        assert result['stage_seconds_total'][stage] > 0
    assert 'maintenance' in result['stage_seconds_total']
    assert 'reporting' in result['stage_seconds_total']
    assert 0 < result['latency_ms']['mean'] <= result['latency_ms']['p99']
    assert result['peak_rss_mb'] > 0
    assert result['peak_rss_percent_of_device_ram'] == pytest.approx(result['peak_rss_mb'] / 1024 * 100, rel=0.01)
    assert result['throughput_flows_per_s'] > 0
    assert result['config']['modelVariant'] == 'dt'
    assert result['config']['ceType'] == 'ice'
    assert result['config']['monitorType'] == 'ce'
    assert result['config']['useMLP'] is False


def test_firce_flags_reach_the_config(tmp_path, in_tmp):
    result = _run(tmp_path, firce_flags=[*FIRCE_FLAGS, '--useMLP'])
    assert result['config']['useMLP'] is True


def test_target_checks_and_soak_record(tmp_path, in_tmp):
    result = _run(tmp_path)
    assert set(result['checks']) == {
        'mean_latency_ok',
        'p99_latency_ok',
        'memory_ok',
        'soak_completed_ok',
        'all_pass',
    }
    assert result['targets']['mean_latency_ms_max'] == 250.0
    assert result['targets']['p99_latency_ms_max'] == 1000.0
    assert result['targets']['memory_percent_max'] == 70.0
    assert result['soak']['target_hours'] == 24.0
    assert result['soak']['crashed'] is False


def test_short_soak_does_not_pass_the_24_hour_target(tmp_path, in_tmp):
    single = _run(tmp_path)
    soaked = _run(tmp_path, '--soakHours', '0.0003')
    assert soaked['flows_processed'] > single['flows_processed']
    assert 0 < soaked['soak']['hours_run'] < 24
    assert soaked['soak']['crashed'] is False
    assert soaked['checks']['soak_completed_ok'] is False
    assert soaked['checks']['all_pass'] is False


def test_detected_drift_times_the_real_retrain(tmp_path, in_tmp, monkeypatch):
    monkeypatch.setattr('firce.runtime.inference._detect_chunk_drift', lambda runtime, clean_chunk: True)
    result = _run(tmp_path, '--load', 'drift')
    assert result['config']['load'] == 'drift'
    assert result['stage_seconds_total']['maintenance'] > 0


@pytest.mark.parametrize('load', ['benign', 'attack'])
def test_label_loads_select_subsets(tmp_path, in_tmp, load):
    result = _run(tmp_path, '--load', load)
    assert 0 < result['flows_processed'] < 150


def test_profiler_defines_no_model_or_drift_detector_of_its_own():
    tree = ast.parse(Path(edge_profile.__file__).read_text())
    classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    assert classes == {'_Profile', '_ChunkTimes', '_Reservoir'}


def _fake_chunk_stages(monkeypatch, per_chunk):
    """Replace process_chunk with one that reports the given (stage, seconds) pairs for each chunk number."""

    def fake(runtime, chunk, num):
        for stage, seconds in per_chunk(num):
            runtime.stage_timer(stage, seconds)

    monkeypatch.setattr(edge_profile, 'process_chunk', fake)


def test_zero_row_chunk_keeps_its_chunk_stage_seconds(tmp_path, in_tmp, monkeypatch):
    def stages(num):
        if num == 0:
            return [('ingest', 0.5)]
        return [('ingest', 0.1), ('features', 0.01), ('inference', 0.01), ('bookkeeping', 0.01)]

    _fake_chunk_stages(monkeypatch, stages)
    result = _run(tmp_path)

    assert result['soak']['crashed'] is False
    assert result['soak']['error'] is None
    assert result['chunks_processed'] == 4
    assert result['flows_processed'] == 3
    assert result['stage_seconds_total']['ingest'] == pytest.approx(0.5 + 3 * 0.1)


def test_two_second_maintenance_on_one_chunk_fails_the_p99_check(tmp_path, in_tmp, monkeypatch):
    def stages(num):
        rows = [('features', 0.001), ('inference', 0.001), ('bookkeeping', 0.001)] * 40
        return [*rows, ('maintenance', 2.0)] if num == 3 else rows

    _fake_chunk_stages(monkeypatch, stages)
    result = _run(tmp_path)

    assert result['checks']['p99_latency_ok'] is False
    assert result['chunk_latency_ms']['p99'] >= 2000
    assert result['flow_latency_full_chunk_ms']['p99'] >= 2000
    assert result['latency_ms']['mean'] < 250
    assert result['checks']['mean_latency_ok'] is True


def test_long_chunk_of_fast_rows_passes_the_p99_check(tmp_path, in_tmp, monkeypatch):
    rows = [('features', 0.01), ('inference', 0.01), ('bookkeeping', 0.01)] * 40
    _fake_chunk_stages(monkeypatch, lambda num: rows)
    result = _run(tmp_path)

    assert result['chunk_latency_ms']['p99'] > 1000
    assert result['flow_latency_full_chunk_ms']['p99'] == pytest.approx(30.0)
    assert result['flow_latency_full_chunk_ms']['mean'] == pytest.approx(30.0)
    assert result['checks']['p99_latency_ok'] is True


def test_report_carries_a_per_chunk_latency_distribution(tmp_path, in_tmp):
    result = _run(tmp_path)
    chunk_latency = result['chunk_latency_ms']
    assert 0 < chunk_latency['mean'] <= chunk_latency['p99']
    assert 'bookkeeping' in result['stage_seconds_total']
    assert result['stage_seconds_total']['bookkeeping'] > 0
