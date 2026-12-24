# firce.edge_profile
"""
Direction 4 edge-feasibility profiling (deck slides 30-31).

Builds FIRCE's real simulation runtime (trained model, scaler, CE drift monitor and retraining path) and replays a
flow CSV through ``process_chunk``, timing ingest, features, inference, drift, maintenance and reporting per flow. One
JSON holds latency, memory, throughput and slide 31's pass/fail targets. Torch is required: the runtime imports it.

Everything after ``--`` is handed to FIRCE's own argument parser, so every firce flag works unchanged:

    uv run python -m firce.edge_profile train.csv flows.csv --out edge.json [--soakHours 24] [--deviceRamMb 1024] \
        -- --modelVariant rf --ceType icp --chunk_size 200
"""

import argparse
import json
import os
import platform
import random
import resource
import sys
import time

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from firce.cli import _build_config_from_args
from firce.runtime.bootstrap import initialize_simulation_runtime
from firce.runtime.inference import process_chunk, set_stage_timer
from firce.utils.arg_parser import parse_sim_args
from firce.utils.config import SimulationConfig

STAGES = ('ingest', 'features', 'inference', 'drift', 'maintenance', 'reporting')
ROW_STAGES = ('features', 'inference')
LABEL_COLUMNS = ('BinLabel', 'MC_Label', 'Label')
NON_FEATURE_COLUMNS = ('src_ip', 'dst_ip', 'timestamp', 'session_id', 'device_id')
BENIGN_LABELS = ('0', 'Benign', 'BENIGN')
LOADS = ('all', 'benign', 'attack', 'drift')
DRIFT_SHIFT = 3.0
LATENCY_SAMPLE_MAX = 100_000

TARGET_MEAN_LATENCY_MS = 250.0
TARGET_P99_LATENCY_MS = 1000.0
TARGET_MEMORY_PERCENT = 70.0
TARGET_SOAK_HOURS = 24.0


def _detect_label_column(header: list[str]) -> str:
    for name in LABEL_COLUMNS:
        if name in header:
            return name
    raise SystemExit(f'no label column found for --load selection (looked for {", ".join(LABEL_COLUMNS)})')


def _load_flows(path: Path, load: str) -> pd.DataFrame:
    """Read the flow CSV and apply the stress load: benign or attack subset, or a feature-shifted drift stream."""
    flows = pd.read_csv(path)
    if flows.empty:
        raise SystemExit(f'{path} has no flow rows')
    if load in ('benign', 'attack'):
        label_col = _detect_label_column(list(flows.columns))
        is_benign = flows[label_col].astype(str).isin(BENIGN_LABELS)
        flows = flows[is_benign if load == 'benign' else ~is_benign].reset_index(drop=True)
        if flows.empty:
            raise SystemExit(f'load {load!r} selects no rows from the CSV')
    elif load == 'drift':
        skip = {*LABEL_COLUMNS, *NON_FEATURE_COLUMNS}
        shifted = [c for c in flows.select_dtypes(include='number').columns if c not in skip]
        flows[shifted] = flows[shifted] * DRIFT_SHIFT
    return flows


def _iter_chunks(flows: pd.DataFrame, chunk_size: int) -> Iterator[pd.DataFrame]:
    for start in range(0, len(flows), chunk_size):
        yield flows.iloc[start : start + chunk_size]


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


def build_config(aggregated: Path, flows: Path, firce_args: list[str]) -> SimulationConfig:
    """Build the SimulationConfig with FIRCE's own parser and builder so every firce flag keeps its meaning."""
    saved = sys.argv
    sys.argv = ['firce', str(aggregated), str(flows), *firce_args]
    try:
        return _build_config_from_args(parse_sim_args())
    finally:
        sys.argv = saved


class _Profile:
    """Accumulates per-stage time, per-flow latency and a bounded latency sample across the replay and the soak."""

    def __init__(self) -> None:
        self.stage_total = dict.fromkeys(STAGES, 0.0)
        self.flows = 0
        self.chunks = 0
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


class _ChunkTimes:
    """Stage-timer sink for one process_chunk call: per-row stages are listed, per-chunk stages are summed."""

    def __init__(self) -> None:
        self.rows: dict[str, list[float]] = {stage: [] for stage in ROW_STAGES}
        self.chunk = dict.fromkeys(STAGES, 0.0)

    def __call__(self, stage: str, seconds: float) -> None:
        if stage in self.rows:
            self.rows[stage].append(seconds)
        else:
            self.chunk[stage] += seconds

    def per_flow(self) -> Iterator[dict[str, float]]:
        """Yield one stage-time dict per processed row, spreading each per-chunk stage evenly over the rows."""
        count = len(self.rows['inference'])
        shared = {stage: seconds / count for stage, seconds in self.chunk.items() if stage not in ROW_STAGES}
        for index in range(count):
            yield {**shared, **{stage: self.rows[stage][index] for stage in ROW_STAGES}}


def _replay_chunk(runtime, chunk: pd.DataFrame, chunk_num: int, stats: _Profile) -> None:
    times = _ChunkTimes()
    set_stage_timer(times)
    try:
        process_chunk(runtime, chunk, chunk_num)
    finally:
        set_stage_timer(None)
    stats.chunks += 1
    for stage_times in times.per_flow():
        stats.record(stage_times)


def profile(
    config: SimulationConfig,
    *,
    load: str = 'all',
    soak_hours: float = 0.0,
    device_ram_mb: float | None = None,
) -> dict:
    """Replay ``config.flows_path`` once (plus a soak loop of ``soak_hours``) and return the profiling result dict."""
    flows = _load_flows(config.flows_path, load)
    runtime = initialize_simulation_runtime(config)
    stats = _Profile()
    crashed, error = False, None
    started = time.perf_counter()
    soak_started = None
    try:
        for chunk_num, chunk in enumerate(_iter_chunks(flows, config.chunk_size)):
            _replay_chunk(runtime, chunk, chunk_num, stats)
        soak_started = time.perf_counter()
        soak_deadline = soak_started + soak_hours * 3600.0
        while time.perf_counter() < soak_deadline:
            for chunk_num, chunk in enumerate(_iter_chunks(flows, config.chunk_size)):
                _replay_chunk(runtime, chunk, chunk_num, stats)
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
        'soak_completed_ok': not crashed and hours_run >= TARGET_SOAK_HOURS,
    }
    return {
        'device': {'platform': platform.platform(), 'machine': platform.machine(), 'ram_mb': round(ram_mb, 1)},
        'config': {
            'train_csv': str(config.aggregated_path),
            'flows_csv': str(config.flows_path),
            'load': load,
            'soak_hours_requested': soak_hours,
            'chunk_size': config.chunk_size,
            'modelVariant': config.model_variant.value,
            'modelType': config.model_type.value,
            'ceType': config.ce_type.value,
            'monitorType': config.monitor_type.value,
            'useMLP': config.use_mlp,
        },
        'flows_processed': stats.flows,
        'chunks_processed': stats.chunks,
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
    argv = sys.argv[1:] if argv is None else argv
    edge_args, _, firce_args = (
        (argv[: argv.index('--')], '--', argv[argv.index('--') + 1 :]) if '--' in argv else (argv, '', [])
    )
    parser = argparse.ArgumentParser(
        description='Direction 4 edge-feasibility profiling of the FIRCE runtime; firce flags go after "--"',
        allow_abbrev=False,
    )
    parser.add_argument('aggregated_file', type=Path, help='training CSV the runtime builds its artifacts from')
    parser.add_argument('flows_file', type=Path, help='flow CSV to replay')
    parser.add_argument('--out', type=Path, required=True, help='JSON output path')
    parser.add_argument('--load', choices=LOADS, default='all', help='benign, attack or drift-heavy stress load')
    parser.add_argument(
        '--soakHours', type=float, default=0.0, help='loop the replay for this many hours (fractions ok)'
    )
    parser.add_argument('--deviceRamMb', type=float, default=None, help='device RAM in MB (default: detected)')
    args = parser.parse_args(edge_args)

    config = build_config(args.aggregated_file, args.flows_file, firce_args)
    result = profile(config, load=args.load, soak_hours=args.soakHours, device_ram_mb=args.deviceRamMb)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f'wrote {args.out} (all_pass={result["checks"]["all_pass"]})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
