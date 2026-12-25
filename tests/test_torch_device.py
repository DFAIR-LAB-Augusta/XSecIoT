from __future__ import annotations

import pytest
import torch

from pydantic import ValidationError

from firce.models import torch_device


@pytest.fixture
def forced_cuda(monkeypatch):
    """CUDA reported available and the smoke test stubbed, so an eager pick_device would record a call."""
    calls = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch_device, '_smoke_test', lambda device: calls.append(device) or (True, ''))
    torch_device.pick_device.cache_clear()
    yield calls
    torch_device.pick_device.cache_clear()


def test_construction_runs_no_smoke_test(sim_config_factory, tmp_path, forced_cuda):
    config = sim_config_factory(tmp_path, device=None)
    assert forced_cuda == []
    assert config.device == torch.device('cuda')
    assert config.device == torch.device('cuda')
    assert len(forced_cuda) == 1


def test_pick_device_is_cached(forced_cuda):
    first = torch_device.pick_device()
    second = torch_device.pick_device()
    assert first == second
    assert len(forced_cuda) == 1


def test_resolve_device_accepts_strings_and_devices():
    assert torch_device.resolve_device('cpu') == torch.device('cpu')
    assert torch_device.resolve_device(torch.device('cpu')) == torch.device('cpu')


@pytest.mark.parametrize('choice', ['cpu', 'cuda', 'cuda:0', 'cuda:12', 'mps', torch.device('cpu')])
def test_valid_device_accepted_at_construction(sim_config_factory, tmp_path, choice):
    assert sim_config_factory(tmp_path, device=choice).device_choice == choice


@pytest.mark.parametrize('choice', ['cuda:x', 'gpu', 'cuda:', 'CPU', 3])
def test_malformed_device_rejected_at_construction(sim_config_factory, tmp_path, choice):
    with pytest.raises(ValidationError):
        sim_config_factory(tmp_path, device=choice)
