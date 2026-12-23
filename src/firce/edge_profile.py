# firce.edge_profile
"""
Direction 4 edge-feasibility profiling (deck slides 30-31).

Replays a flow CSV through ingest, features, inference, drift, maintenance and reporting, timing each stage per
flow, and writes one JSON with latency, memory, throughput and slide 31's pass/fail targets. The default
``template`` model is scikit-learn plus the template reporter and never imports torch, so it fits the template-only
device tiers; ``--model feedforward`` imports torch lazily for the local-LLM tiers.

    uv run python -m firce.edge_profile flows.csv --out edge.json [--soakHours 24] [--deviceRamMb 1024]
"""

import argparse
import csv
import json
import os
import platform
import random
import resource
import sys
import time

from collections import deque
from pathlib import Path

STAGES = ('ingest', 'features', 'inference', 'drift', 'maintenance', 'reporting')
LABEL_COLUMNS = ('BinLabel', 'MC_Label', 'Label')
NON_FEATURE_COLUMNS = ('src_ip', 'dst_ip', 'timestamp', 'session_id')
BENIGN_LABELS = ('0', 'Benign', 'BENIGN')
LOADS = ('all', 'benign', 'attack', 'drift')
DRIFT_SHIFT = 3.0
DRIFT_WINDOW = 50
DRIFT_Z = 3.0
MAINTENANCE_MIN_BUFFER = 32
MAINTENANCE_BUFFER_MAX = 512
LATENCY_SAMPLE_MAX = 100_000

TARGET_MEAN_LATENCY_MS = 250.0
TARGET_P99_LATENCY_MS = 1000.0
TARGET_MEMORY_PERCENT = 70.0
TARGET_SOAK_HOURS = 24.0


def _detect_label_column(header: list[str], requested: str | None) -> str:
    if requested:
        if requested not in header:
            raise SystemExit(f'label column {requested!r} not in CSV')
        return requested
    for name in LABEL_COLUMNS:
        if name in header:
            return name
    raise SystemExit(f'no label column found; pass --labelCol (looked for {", ".join(LABEL_COLUMNS)})')


def _read_rows(path: Path, label_col: str | None) -> tuple[list[dict], list[str], str]:
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        label_col = _detect_label_column(header, label_col)
        rows = list(reader)
    if not rows:
        raise SystemExit(f'{path} has no flow rows')
    return rows, header, label_col


def _select_load(rows: list[dict], label_col: str, load: str) -> list[dict]:
    if load == 'benign':
        selected = [r for r in rows if r[label_col] in BENIGN_LABELS]
    elif load == 'attack':
        selected = [r for r in rows if r[label_col] not in BENIGN_LABELS]
    else:
        selected = rows
    if not selected:
        raise SystemExit(f'load {load!r} selects no rows from the CSV')
    return selected


def _to_vector(row: dict, features: list[str]) -> list[float]:
    return [float(row[name] or 0.0) for name in features]


def _device_ram_mb(override: float | None) -> float:
    if override:
        return override
    try:
        with open('/proc/meminfo') as handle:
            for line in handle:
                if line.startswith('MemTotal:'):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / (1024 * 1024)


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == 'darwin' else peak / 1024


class _SklearnModel:
    """Template-tier model: linear classifier whose per-feature contributions feed the template reporter."""

    def __init__(self, features: list[str]):
        self.features = features
        self.classes = [0, 1]

    def fit(self, x: list[list[float]], y: list[int]) -> None:
        import numpy as np

        from sklearn.linear_model import LogisticRegression

        self._np = np
        self._clf = LogisticRegression(max_iter=200)
        if len(set(y)) < 2:
            y = [*y[:-1], 1 - y[-1]]
        self._clf.fit(np.asarray(x), np.asarray(y))

    def predict(self, vec: list[float]) -> tuple[int, float, dict[str, float]]:
        x = self._np.asarray([vec])
        proba = self._clf.predict_proba(x)[0]
        label = int(proba.argmax())
        contributions = self._clf.coef_[0] * x[0]
        if label == 0:
            contributions = -contributions
        return label, float(proba.max()), dict(zip(self.features, contributions.tolist(), strict=True))


class _TorchModel:
    """Local-LLM-tier model: small feedforward net; torch is imported only here."""

    def __init__(self, features: list[str]):
        self.features = features

    def fit(self, x: list[list[float]], y: list[int]) -> None:
        import torch

        self._torch = torch
        torch.manual_seed(0)
        self._net = torch.nn.Sequential(
            torch.nn.Linear(len(self.features), 32), torch.nn.ReLU(), torch.nn.Linear(32, 2)
        )
        xt, yt = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
        opt = torch.optim.Adam(self._net.parameters(), lr=1e-2)
        for _ in range(30):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(self._net(xt), yt).backward()
            opt.step()
        self._net.eval()

    def predict(self, vec: list[float]) -> tuple[int, float, dict[str, float]]:
        torch = self._torch
        with torch.no_grad():
            proba = torch.softmax(self._net(torch.tensor([vec], dtype=torch.float32)), dim=1)[0]
        label = int(proba.argmax())
        return label, float(proba.max()), {name: value for name, value in zip(self.features, vec, strict=True)}


class _Profile:
    """Accumulates per-stage time, per-flow latency and a bounded latency sample across the replay and the soak."""

    def __init__(self) -> None:
        self.stage_total = dict.fromkeys(STAGES, 0.0)
        self.flows = 0
        self.latency_sum = 0.0
        self.sample: list[float] = []
        self._rng = random.Random(0)

    def record(self, stage_times: dict[str, float]) -> None:
        latency = sum(stage_times.values())
        for stage, seconds in stage_times.items():
            self.stage_total[stage] += seconds
        self.flows += 1
        self.latency_sum += latency
        if len(self.sample) < LATENCY_SAMPLE_MAX:
            self.sample.append(latency)
        else:
            slot = self._rng.randrange(self.flows)
            if slot < LATENCY_SAMPLE_MAX:
                self.sample[slot] = latency

    def p99(self) -> float:
        ordered = sorted(self.sample)
        return ordered[min(len(ordered) - 1, int(0.99 * len(ordered)))] if ordered else 0.0


class _Replayer:
    def __init__(self, model, features, mean, std, label_of, drift_shift: bool):
        from firce.novelty.template_report import generate_template_report

        self._report = generate_template_report
        self.model, self.features, self.mean, self.std = model, features, mean, std
        self.label_of = label_of
        self.shift = DRIFT_SHIFT if drift_shift else 1.0
        self.window: deque[float] = deque(maxlen=DRIFT_WINDOW)
        self.baseline = (0.5, 0.25)
        self.buffer_x: deque[list[float]] = deque(maxlen=MAINTENANCE_BUFFER_MAX)
        self.buffer_y: deque[int] = deque(maxlen=MAINTENANCE_BUFFER_MAX)
        self.drifted = False

    def flow(self, row: dict) -> dict[str, float]:
        clock = time.perf_counter
        t0 = clock()
        raw = _to_vector(row, self.features)
        t1 = clock()
        vec = [(v - m) / s * self.shift for v, m, s in zip(raw, self.mean, self.std, strict=True)]
        t2 = clock()
        label, confidence, contributions = self.model.predict(vec)
        t3 = clock()
        self.window.append(confidence)
        if len(self.window) == DRIFT_WINDOW:
            mu, sd = self.baseline
            self.drifted = abs(sum(self.window) / DRIFT_WINDOW - mu) > DRIFT_Z * sd / DRIFT_WINDOW**0.5
        t4 = clock()
        self.buffer_x.append(vec)
        self.buffer_y.append(self.label_of(row))
        if self.drifted and len(self.buffer_x) >= MAINTENANCE_MIN_BUFFER:
            self.model.fit(list(self.buffer_x), list(self.buffer_y))
            self.drifted = False
            self.window.clear()
        t5 = clock()
        self._report(
            {'predicted_class': str(label), 'contributions': contributions}, {'max_softmax': confidence}, top_k=5
        )
        t6 = clock()
        return dict(zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5), strict=True))


def _build(rows, features, label_col, model_name):
    cols = list(zip(*(_to_vector(r, features) for r in rows), strict=True))
    mean = [sum(c) / len(c) for c in cols]
    std = [(sum((v - m) ** 2 for v in c) / len(c)) ** 0.5 or 1.0 for c, m in zip(cols, mean, strict=True)]
    x = [[(v - m) / s for v, m, s in zip(_to_vector(r, features), mean, std, strict=True)] for r in rows]
    y = [0 if r[label_col] in BENIGN_LABELS else 1 for r in rows]
    model = _TorchModel(features) if model_name == 'feedforward' else _SklearnModel(features)
    model.fit(x, y)
    return model, mean, std


def profile(
    csv_path: Path,
    *,
    model: str = 'template',
    load: str = 'all',
    soak_hours: float = 0.0,
    device_ram_mb: float | None = None,
    label_col: str | None = None,
) -> dict:
    """Replay the CSV once (plus a soak loop of ``soak_hours``) and return the profiling result dict."""
    all_rows, header, label_col = _read_rows(csv_path, label_col)
    features = [c for c in header if c != label_col and c not in NON_FEATURE_COLUMNS]
    fitted, mean, std = _build(all_rows, features, label_col, model)
    rows = _select_load(all_rows, label_col, load)
    replayer = _Replayer(
        fitted, features, mean, std, lambda r: 0 if r[label_col] in BENIGN_LABELS else 1, load == 'drift'
    )
    stats = _Profile()
    crashed, error = False, None
    soak_deadline = time.perf_counter() + soak_hours * 3600.0
    started = time.perf_counter()
    soak_started = None
    try:
        for row in rows:
            stats.record(replayer.flow(row))
        soak_started = time.perf_counter()
        while time.perf_counter() < soak_deadline:
            for row in rows:
                stats.record(replayer.flow(row))
    except Exception as exc:
        crashed, error = True, f'{type(exc).__name__}: {exc}'
    wall = time.perf_counter() - started
    hours_run = (time.perf_counter() - soak_started) / 3600.0 if soak_started is not None else 0.0

    ram_mb = _device_ram_mb(device_ram_mb)
    rss_mb = _peak_rss_mb()
    mean_ms = stats.latency_sum / stats.flows * 1000 if stats.flows else 0.0
    p99_ms = stats.p99() * 1000
    memory_percent = rss_mb / ram_mb * 100
    checks = {
        'mean_latency_ok': mean_ms <= TARGET_MEAN_LATENCY_MS,
        'p99_latency_ok': p99_ms <= TARGET_P99_LATENCY_MS,
        'memory_ok': memory_percent <= TARGET_MEMORY_PERCENT,
        'soak_completed_ok': not crashed,
    }
    return {
        'device': {'platform': platform.platform(), 'machine': platform.machine(), 'ram_mb': round(ram_mb, 1)},
        'config': {'csv': str(csv_path), 'model': model, 'load': load, 'soak_hours_requested': soak_hours},
        'flows_processed': stats.flows,
        'stage_seconds_total': {s: round(t, 6) for s, t in stats.stage_total.items()},
        'stage_ms_mean': {s: round(t / stats.flows * 1000, 6) for s, t in stats.stage_total.items()}
        if stats.flows
        else {},
        'latency_ms': {'mean': round(mean_ms, 6), 'p99': round(p99_ms, 6)},
        'peak_rss_mb': round(rss_mb, 1),
        'peak_rss_percent_of_device_ram': round(memory_percent, 2),
        'throughput_flows_per_s': round(stats.flows / wall, 2) if wall > 0 else 0.0,
        'soak': {
            'target_hours': TARGET_SOAK_HOURS,
            'hours_run': round(hours_run, 6),
            'crashed': crashed,
            'error': error,
        },
        'targets': {
            'mean_latency_ms_max': TARGET_MEAN_LATENCY_MS,
            'p99_latency_ms_max': TARGET_P99_LATENCY_MS,
            'memory_percent_max': TARGET_MEMORY_PERCENT,
            'soak_hours_target': TARGET_SOAK_HOURS,
        },
        'checks': {**checks, 'all_pass': all(checks.values())},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Direction 4 edge-feasibility profiling of the FIRCE flow pipeline')
    parser.add_argument('csv', type=Path, help='flow CSV to replay')
    parser.add_argument('--out', type=Path, required=True, help='JSON output path')
    parser.add_argument('--model', choices=('template', 'feedforward'), default='template')
    parser.add_argument('--load', choices=LOADS, default='all', help='benign, attack or drift-heavy stress load')
    parser.add_argument(
        '--soakHours', type=float, default=0.0, help='loop the replay for this many hours (fractions ok)'
    )
    parser.add_argument('--deviceRamMb', type=float, default=None, help='device RAM in MB (default: detected)')
    parser.add_argument('--labelCol', default=None)
    args = parser.parse_args(argv)

    result = profile(
        args.csv,
        model=args.model,
        load=args.load,
        soak_hours=args.soakHours,
        device_ram_mb=args.deviceRamMb,
        label_col=args.labelCol,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f'wrote {args.out} (all_pass={result["checks"]["all_pass"]})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
