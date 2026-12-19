import numpy as np
import pandas as pd
import pytest
import torch

from firce.utils.config import CEType, ModelType, ModelVariant, SimulationConfig


@pytest.fixture
def device() -> torch.device:
    return torch.device('cpu')


@pytest.fixture
def sim_config_factory(device):
    def _make(tmp_path, **overrides):
        dummy = tmp_path / 'dummy.csv'
        if not dummy.exists():
            dummy.write_text('a\n1\n')
        defaults = dict(
            model_type=ModelType.MULTI,
            model_variant=ModelVariant.DT,
            ce_type=CEType.NONE,
            aggregated_path=dummy,
            flows_path=dummy,
            is_unsw=False,
            seed=0,
            device=device,
        )
        defaults.update(overrides)
        return SimulationConfig(**defaults)

    return _make


@pytest.fixture
def binary_flow_csv_factory():
    def _make(tmp_path, n=60, seed=0, dirname='DS'):
        rng = np.random.default_rng(seed)
        ds_dir = tmp_path / dirname
        ds_dir.mkdir(exist_ok=True)
        csv_path = ds_dir / 'flows.csv'
        labels = np.array(['Benign', 'Attack'])
        idx = rng.integers(0, 2, size=n)
        df = pd.DataFrame({
            'device_id': range(n),
            'session_id': range(n),
            'src_ip': ['192.168.1.1'] * n,
            'dst_ip': ['192.168.1.2'] * n,
            'src_port': rng.integers(1024, 65535, size=n),
            'dst_port': rng.integers(1, 1024, size=n),
            'protocol': rng.integers(0, 2, size=n),
            'timestamp': ['01-01-2020 00:00'] * n,
            'flow_duration': rng.random(n) * 100,
            'tot_fwd_pkt': rng.integers(1, 50, size=n),
            'tot_bwd_pkts': rng.integers(0, 50, size=n),
            'totlen_fwd_pkts': rng.random(n) * 1000,
            'totlen_bwd_pkts': rng.random(n) * 1000,
            'Label': labels[idx],
        })
        df.to_csv(csv_path, index=False)
        return csv_path

    return _make


@pytest.fixture
def multiclass_flow_csv_factory():
    def _make(tmp_path, n=60, seed=0, dirname='DS'):
        rng = np.random.default_rng(seed)
        ds_dir = tmp_path / dirname
        ds_dir.mkdir(exist_ok=True)
        csv_path = ds_dir / 'flows.csv'
        labels = np.array(['Benign', 'PortScan', 'XMasAttack'])
        idx = rng.integers(0, 3, size=n)
        df = pd.DataFrame({
            'device_id': range(n),
            'session_id': range(n),
            'src_ip': ['192.168.1.1'] * n,
            'dst_ip': ['192.168.1.2'] * n,
            'src_port': rng.integers(1024, 65535, size=n),
            'dst_port': rng.integers(1, 1024, size=n),
            'protocol': rng.integers(0, 2, size=n),
            'timestamp': ['01-01-2020 00:00'] * n,
            'flow_duration': rng.random(n) * 100,
            'tot_fwd_pkt': rng.integers(1, 50, size=n),
            'tot_bwd_pkts': rng.integers(0, 50, size=n),
            'totlen_fwd_pkts': rng.random(n) * 1000,
            'totlen_bwd_pkts': rng.random(n) * 1000,
            'MC_Label': labels[idx],
        })
        df.to_csv(csv_path, index=False)
        return csv_path

    return _make


@pytest.fixture
def rg3_tree():
    """Build a tiny RG3-shaped tree (sessions/, review/) and its manifest under a tmp_path."""
    import hashlib
    import json

    from pathlib import Path
    from types import SimpleNamespace

    from firce.experiments.rg3_manifest import DeviceMap, RG3Manifest, SessionEntry

    default_rows = [
        dict(
            src_ip='192.168.30.10', dst_ip='8.8.8.8', label='background', timestamp='2026-12-05T18:07:05.770812+00:00'
        ),
        dict(src_ip='8.8.8.8', dst_ip='192.168.30.1', label='HTTP_Flood', timestamp='2026-12-05T18:07:06+00:00'),
        dict(
            src_ip='192.168.30.99',
            dst_ip='192.168.30.10',
            label='quarantine:no_service',
            attempt_key='20261205T180809Z-f241e9:Slowloris:1',
            timestamp='2026-12-05T18:07:07.5+00:00',
        ),
        dict(src_ip='1.1.1.1', dst_ip='2.2.2.2', label='ambiguous', timestamp='2026-12-05T18:07:08+00:00'),
    ]

    def _make(root: Path, sessions: list[dict]):
        root = Path(root)
        entries = []
        for spec in sessions:
            tag = spec['tag']
            split = spec.get('split', 'train')
            passive = spec.get('passive', f'p-{tag}')
            review = spec.get('review', f'20261205T000000Z-{tag}')
            entries.append(
                SessionEntry(
                    tag=tag,
                    split=split,
                    passive=passive,
                    review=None if split == 'pending' else review,
                    provisional=spec.get('provisional', False),
                )
            )
            if split == 'pending':
                continue
            if split in ('known_eval', 'heldout_eval'):
                logs_dir = root / 'active' / f'20261205T000000Z-{tag}' / 'logs'
                logs_dir.mkdir(parents=True)
                gt_rows = [dict(session_id=tag, target_ip='192.168.30.10', **row) for row in spec.get('gt', [])]
                pd.DataFrame(
                    gt_rows,
                    columns=['session_id', 'device', 'target_ip', 'label', 'attempt', 'start_unix', 'end_unix'],
                ).to_csv(logs_dir / f'camA_{tag}_GT.csv', index=False)
            rows = spec.get('rows', default_rows)
            flows_dir = root / 'sessions' / passive / 'flows'
            flows_dir.mkdir(parents=True)
            flow_csv = flows_dir / f'{tag}_flow.csv'
            pd.DataFrame({
                'src_ip': [r['src_ip'] for r in rows],
                'dst_ip': [r['dst_ip'] for r in rows],
                'src_port': [1000 + i for i in range(len(rows))],
                'dst_port': [80] * len(rows),
                'protocol': [6] * len(rows),
                'timestamp': [r['timestamp'] for r in rows],
                'flow_duration': [float(i) for i in range(len(rows))],
            }).to_csv(flow_csv, index=False)
            digest = hashlib.sha256(flow_csv.read_bytes()).hexdigest()
            (flows_dir / 'sha256.json').write_text(json.dumps({'pcap': 'x', 'csv': digest}))
            review_dir = root / 'review' / review
            review_dir.mkdir(parents=True)
            pd.DataFrame({
                'flow_row': range(len(rows)),
                'src_ip': [r['src_ip'] for r in rows],
                'src_port': [1000 + i for i in range(len(rows))],
                'dst_ip': [r['dst_ip'] for r in rows],
                'dst_port': [80] * len(rows),
                'protocol': [6] * len(rows),
                'timestamp': [r['timestamp'] for r in rows],
                'proposed_label': [r['label'] for r in rows],
                'attempt_key': [r.get('attempt_key', '') for r in rows],
                'basis': ['test'] * len(rows),
            }).to_csv(review_dir / 'flow_labels.csv', index=False)
            (review_dir / 'summary.json').write_text(
                json.dumps({'inputs': {'flow_csv': {'path': '/elsewhere/x.csv', 'sha256': digest}}})
            )
        devices = DeviceMap(
            devices={'192.168.30.10': 'camA'},
            infrastructure={'192.168.30.1': 'gateway'},
            attacker_ips=frozenset({'192.168.30.99'}),
        )
        return SimpleNamespace(
            root=root,
            manifest=RG3Manifest(data_root=root, sessions=tuple(entries)),
            devices=devices,
            flow_csv=lambda tag: next((root / 'sessions' / f'p-{tag}' / 'flows').glob('*_flow.csv')),
            labels_csv=lambda review: root / 'review' / review / 'flow_labels.csv',
            summary_json=lambda review: root / 'review' / review / 'summary.json',
        )

    _make.default_rows = default_rows
    return _make
