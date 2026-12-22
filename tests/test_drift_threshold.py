import sys

import numpy as np
import pytest

from sklearn.tree import DecisionTreeClassifier

from firce.cli import _build_config_from_args
from firce.drift_monitor.conformal_monitor import ConformalDriftMonitor
from firce.drift_monitor.factory import build_monitor
from firce.utils.arg_parser import parse_sim_args
from firce.utils.config import CEType, ModelType, ModelVariant, MonitorType, SimulationConfig


def _make_config(tmp_path, **overrides):
    dummy = tmp_path / 'dummy.csv'
    dummy.write_text('a\n1\n')
    defaults = dict(
        model_type=ModelType.BINARY,
        model_variant=ModelVariant.DT,
        ce_type=CEType.ICE,
        aggregated_path=dummy,
        flows_path=dummy,
        is_unsw=False,
        seed=0,
        monitor_type=MonitorType.CE,
    )
    defaults.update(overrides)
    return SimulationConfig(**defaults)


def _stubbed_monitor(tmp_path, flags, **overrides):
    monitor = build_monitor(_make_config(tmp_path, **overrides), model=DecisionTreeClassifier(random_state=0))
    monitor._evaluator.detect_drift = lambda X: np.asarray(flags, dtype=bool)
    return monitor


def _parse(monkeypatch, *extra, files=('agg.csv', 'flows.csv')):
    monkeypatch.setattr(sys, 'argv', ['firce', *files, *extra])
    return parse_sim_args()


@pytest.mark.parametrize(
    ['flags', 'expected'],
    [
        ([False, False, False, False], False),
        ([True, False, False, False], True),
        ([True, True, True, True], True),
    ],
)
def test_default_threshold_matches_any_row_rule(tmp_path, flags, expected):
    monitor = _stubbed_monitor(tmp_path, flags)

    result = monitor.detect(np.zeros((len(flags), 1)))

    assert result.chunk_drift is expected
    assert result.chunk_drift == bool(np.asarray(flags).any())


@pytest.mark.parametrize(
    ['flags', 'expected'],
    [
        ([True, False, False, False], False),
        ([True, True, False, False], False),
        ([True, True, True, False], True),
    ],
)
def test_threshold_half_requires_fraction_above_tau(tmp_path, flags, expected):
    monitor = _stubbed_monitor(tmp_path, flags, drift_threshold=0.5)

    result = monitor.detect(np.zeros((len(flags), 1)))

    assert result.chunk_drift is expected
    assert result.metadata['flagged_fraction'] == pytest.approx(sum(flags) / len(flags))


@pytest.mark.parametrize('value', ['-0.1', '1.0', '1.5'])
def test_cli_rejects_out_of_range_threshold(monkeypatch, capsys, value):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, '--driftThreshold', value)

    assert 'must be in [0, 1)' in capsys.readouterr().err


@pytest.mark.parametrize('value', [-0.1, 1.0, 1.5])
def test_config_rejects_out_of_range_threshold(tmp_path, value):
    with pytest.raises(ValueError, match='drift_threshold'):
        _make_config(tmp_path, drift_threshold=value)


def test_cli_default_is_zero(monkeypatch):
    assert _parse(monkeypatch).driftThreshold == 0.0


def test_value_travels_from_cli_to_monitor(monkeypatch, tmp_path):
    dummy = tmp_path / 'dummy.csv'
    dummy.write_text('a\n1\n')
    args = _parse(monkeypatch, '--driftThreshold', '0.25', files=(str(dummy), str(dummy)))
    config = _build_config_from_args(args)

    monitor = build_monitor(config, model=DecisionTreeClassifier(random_state=0))

    assert config.drift_threshold == 0.25
    assert isinstance(monitor, ConformalDriftMonitor)
    assert monitor._drift_threshold == 0.25
