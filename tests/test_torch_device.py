from __future__ import annotations

import torch

from firce.models import torch_device


def test_construction_runs_no_smoke_test(sim_config_factory, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(torch_device, '_smoke_test', lambda device: calls.append(device) or (True, ''))
    torch_device.pick_device.cache_clear()
    config = sim_config_factory(tmp_path, device=None)
    assert calls == []
    assert isinstance(config.device, torch.device)
    assert config.device == config.device
    assert len(calls) <= 1
    torch_device.pick_device.cache_clear()


def test_pick_device_is_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch_device, '_smoke_test', lambda device: calls.append(device) or (True, ''))
    torch_device.pick_device.cache_clear()
    try:
        first = torch_device.pick_device()
        second = torch_device.pick_device()
    finally:
        torch_device.pick_device.cache_clear()
    assert first == second
    assert len(calls) == 1


def test_resolve_device_accepts_strings_and_devices():
    assert torch_device.resolve_device('cpu') == torch.device('cpu')
    assert torch_device.resolve_device(torch.device('cpu')) == torch.device('cpu')
