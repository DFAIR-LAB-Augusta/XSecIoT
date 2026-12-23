import sys

import pytest

from firce.cli import _build_config_from_args
from firce.utils.arg_parser import parse_sim_args


def _config(monkeypatch, tmp_path, *extra):
    dummy = tmp_path / 'dummy.csv'
    dummy.write_text('a\n1\n')
    monkeypatch.setattr(sys, 'argv', ['firce', str(dummy), str(dummy), *extra])
    return _build_config_from_args(parse_sim_args())


def test_guarded_flags_reach_config(monkeypatch, tmp_path):
    config = _config(monkeypatch, tmp_path, '--guarded', '--guardedHoldout', '0.3', '--guardedDelta', '0.01')

    assert config.guarded is True
    assert config.guarded_holdout == 0.3
    assert config.guarded_delta == 0.01


def test_guarded_defaults(monkeypatch, tmp_path):
    config = _config(monkeypatch, tmp_path)

    assert config.guarded is False
    assert config.guarded_holdout == 0.2
    assert config.guarded_delta == 0.0


@pytest.mark.parametrize('value', ['0', '1'])
def test_guarded_holdout_bounds_rejected(monkeypatch, tmp_path, value):
    with pytest.raises(SystemExit):
        _config(monkeypatch, tmp_path, '--guardedHoldout', value)
