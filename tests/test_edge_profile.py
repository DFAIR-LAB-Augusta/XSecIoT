import json
import subprocess
import sys

from pathlib import Path

import pytest

from firce.edge_profile import STAGES, main

FIXTURE = Path(__file__).parent / 'fixtures' / 'edge_flows.csv'


def _run(tmp_path: Path, *extra: str) -> dict:
    out = tmp_path / 'edge.json'
    assert main([str(FIXTURE), '--out', str(out), '--deviceRamMb', '1024', *extra]) == 0
    return json.loads(out.read_text())


def test_report_has_stage_latency_memory_and_throughput(tmp_path):
    result = _run(tmp_path)
    assert set(result['stage_seconds_total']) == set(STAGES)
    assert result['flows_processed'] == 150
    assert 0 < result['latency_ms']['mean'] <= result['latency_ms']['p99']
    assert result['peak_rss_mb'] > 0
    assert result['peak_rss_percent_of_device_ram'] == pytest.approx(result['peak_rss_mb'] / 1024 * 100, rel=0.01)
    assert result['throughput_flows_per_s'] > 0


def test_target_checks_and_soak_record(tmp_path):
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


def test_fractional_soak_loops_replay(tmp_path):
    single = _run(tmp_path)
    soaked = _run(tmp_path, '--soakHours', '0.0003')
    assert soaked['flows_processed'] > single['flows_processed']
    assert 0 < soaked['soak']['hours_run'] < 0.01


@pytest.mark.parametrize('load', ['benign', 'attack', 'drift'])
def test_stress_loads_run(tmp_path, load):
    assert _run(tmp_path, '--load', load)['config']['load'] == load


def test_template_path_runs_with_torch_blocked(tmp_path):
    out = tmp_path / 'edge.json'
    code = f"""
import importlib.abc, sys

class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == 'torch' or name.startswith('torch.'):
            raise ImportError('torch blocked')

sys.meta_path.insert(0, _Block())
from firce.edge_profile import main
assert main([{str(FIXTURE)!r}, '--out', {str(out)!r}]) == 0
assert 'torch' not in sys.modules
"""
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(out.read_text())['flows_processed'] == 150


def test_feedforward_model_path(tmp_path):
    pytest.importorskip('torch')
    assert _run(tmp_path, '--model', 'feedforward')['config']['model'] == 'feedforward'
