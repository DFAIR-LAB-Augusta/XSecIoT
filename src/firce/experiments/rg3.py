"""RG3 session loader: joins each manifest session's flow CSV to its review labels for Direction 3."""

from __future__ import annotations

import dataclasses
import json
import re

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from firce.classes import DEFAULT_HELD_OUT, KNOWN_CLASSES, canonicalize_label
from firce.experiments.paths import RG3_TIMESTAMP_FORMAT
from firce.experiments.rg3_manifest import load_device_map, load_manifest
from firce.experiments.split import SplitResult

if TYPE_CHECKING:
    from pathlib import Path

    from firce.experiments.preset_types import DatasetPreset
    from firce.experiments.rg3_manifest import DeviceMap, RG3Manifest, SessionEntry

LOADED_SPLITS = ('train', 'calibration', 'known_eval', 'heldout_eval')
KEY_COLUMNS = ('src_ip', 'src_port', 'dst_ip', 'dst_port', 'protocol', 'timestamp')
LABEL_COLUMNS = ('flow_row', *KEY_COLUMNS, 'proposed_label', 'attempt_key')
ADDED_COLUMNS = ('Label', 'device_id', 'session_id', 'provenance')
GT_SPLITS = ('known_eval', 'heldout_eval')
GT_SOURCE_COLUMNS = ('device', 'label', 'attempt', 'start_unix', 'end_unix')
GT_COLUMNS = ('tag', *GT_SOURCE_COLUMNS)
CHANGE_POINT_COLUMNS = ('tag', 'unix', 'kind', 'device', 'note')


class RG3LoadError(ValueError):
    """An RG3 session failed a join, integrity or label check."""


@dataclass(frozen=True)
class RG3Report:
    """What the loader kept, dropped and skipped."""

    dropped: dict[str, dict[str, int]] = field(default_factory=dict)
    class_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    absent_classes: tuple[str, ...] = ()
    pending_tags: tuple[str, ...] = ()
    provisional_tags: tuple[str, ...] = ()
    gt_attempts: dict[str, int] = field(default_factory=dict)
    unmatched_gt: dict[str, dict[str, int]] = field(default_factory=dict)


def _empty_gt() -> pd.DataFrame:
    return pd.DataFrame({column: [] for column in GT_COLUMNS})


def _change_points_frame(entries: list[SessionEntry]) -> pd.DataFrame:
    rows = [
        (entry.tag, point.unix, point.kind, point.device, point.note)
        for entry in entries
        for point in entry.change_points
    ]
    return pd.DataFrame(rows, columns=list(CHANGE_POINT_COLUMNS))


@dataclass(frozen=True)
class RG3Load:
    """Loaded RG3 splits, the stream sessions' ground-truth attempts, change points, capture days and the report."""

    frames: dict[str, pd.DataFrame]
    report: RG3Report
    gt: pd.DataFrame = field(default_factory=_empty_gt)
    change_points: pd.DataFrame = field(default_factory=lambda: _change_points_frame([]))
    session_days: dict[str, str] = field(default_factory=dict)

    def format_report(self) -> list[str]:
        """Text lines describing per-session drops, per-split class counts and absent classes."""
        lines = []
        for tag, counts in self.report.dropped.items():
            dropped = ', '.join(f'{label}={n}' for label, n in sorted(counts.items())) or 'none'
            lines.append(f'dropped in {tag}: {dropped}')
        for split, counts in self.report.class_counts.items():
            body = ', '.join(f'{cls}={n}' for cls, n in sorted(counts.items())) or 'empty'
            lines.append(f'{split}: {body}')
        lines.append('absent classes: ' + (', '.join(self.report.absent_classes) or 'none'))
        lines.append('pending sessions: ' + (', '.join(self.report.pending_tags) or 'none'))
        lines.append('provisional sessions: ' + (', '.join(self.report.provisional_tags) or 'none'))
        for tag, n in self.report.gt_attempts.items():
            lines.append(f'held-out GT attempts in {tag}: {n}')
        for tag, by_device in self.report.unmatched_gt.items():
            body = ', '.join(f'{device}={n}' for device, n in sorted(by_device.items())) or 'none'
            lines.append(f'unmatched GT in {tag}: {body}')
        return lines


def _is_dropped(label: str) -> bool:
    return label in ('ambiguous', 'unattributed_attacker') or label.startswith(('review:', 'Config_Tamper_'))


def _canonical(label: str, tag: str) -> str:
    try:
        return canonicalize_label(label)
    except ValueError:
        raise RG3LoadError(f'{tag}: label {label!r} is outside the RG3 vocabulary') from None


def _quarantine_class(attempt_key: str, tag: str) -> str:
    parts = attempt_key.split(':')
    if len(parts) != 3 or not parts[1]:
        raise RG3LoadError(f'{tag}: quarantine row has malformed attempt_key {attempt_key!r}')
    return parts[1]


def _map_labels(proposed: pd.Series, attempt_key: pd.Series, tag: str) -> tuple[pd.Series, pd.Series]:
    """Return the canonical label per row (None where dropped) and the full proposed-label series."""
    quarantine = proposed.str.startswith('quarantine:')
    resolved = proposed.copy()
    keys = attempt_key[quarantine]
    resolved[quarantine] = keys.map({key: _quarantine_class(key, tag) for key in keys.unique()})
    mapping: dict[str, str | None] = {}
    for label in resolved.unique():
        if label == 'background':
            mapping[label] = 'Benign'
        elif _is_dropped(label):
            mapping[label] = None
        else:
            mapping[label] = _canonical(label, tag)
    return resolved.map(mapping), proposed


def _newest_review(data_root: Path, entry: SessionEntry) -> Path:
    pattern = re.compile(rf'^\d{{8}}T\d{{6}}Z-{re.escape(entry.tag)}(-r\d+)?$')
    review_root = data_root / 'review'
    named = review_root / str(entry.review)
    if not named.is_dir():
        raise RG3LoadError(f'{entry.tag}: review folder {entry.review!r} not found under {review_root}')
    candidates = [p.name for p in review_root.iterdir() if p.is_dir() and pattern.match(p.name)]
    newest = max(candidates, default=None)
    if newest != entry.review:
        raise RG3LoadError(f'{entry.tag}: manifest names review {entry.review!r} but the newest is {newest!r}')
    return named


def _read_session(data_root: Path, entry: SessionEntry, devices: DeviceMap) -> tuple[pd.DataFrame, dict[str, int]]:
    tag = entry.tag
    review_dir = _newest_review(data_root, entry)
    flows_dir = data_root / 'sessions' / entry.passive / 'flows'
    csvs = list(flows_dir.glob('*_flow.csv'))
    if len(csvs) != 1:
        raise RG3LoadError(f'{tag}: expected exactly one *_flow.csv in {flows_dir}, found {len(csvs)}')
    recorded = json.loads((flows_dir / 'sha256.json').read_text())['csv']
    summary = json.loads((review_dir / 'summary.json').read_text())
    try:
        reviewed = summary['inputs']['flow_csv']['sha256']
    except (KeyError, TypeError):
        raise RG3LoadError(f'{tag}: {review_dir.name}/summary.json lacks inputs.flow_csv.sha256') from None
    if reviewed != recorded:
        raise RG3LoadError(f'{tag}: review labels flow CSV {reviewed}, session holds {recorded}')

    flows = pd.read_csv(csvs[0])
    labels = pd.read_csv(review_dir / 'flow_labels.csv', usecols=list(LABEL_COLUMNS), dtype=str, keep_default_na=False)
    if len(flows) != len(labels):
        raise RG3LoadError(f'{tag}: flow CSV has {len(flows)} rows, flow_labels has {len(labels)}')
    if not (labels['flow_row'].to_numpy() == [str(i) for i in range(len(labels))]).all():
        raise RG3LoadError(f'{tag}: flow_labels flow_row is not the 0-based row position')
    for column in KEY_COLUMNS:
        bad = flows[column].astype(str).to_numpy() != labels[column].to_numpy()
        if bad.any():
            row = int(bad.argmax())
            raise RG3LoadError(f'{tag}: {column} differs at flow_row {row}')
    clash = set(ADDED_COLUMNS) & set(flows.columns)
    if clash:
        raise RG3LoadError(f'{tag}: flow CSV already has columns {sorted(clash)}')

    mapped, original = _map_labels(labels['proposed_label'], labels['attempt_key'], tag)
    keep = mapped.notna().to_numpy()
    dropped = dict(Counter(original[~keep]))
    if entry.split in ('train', 'calibration'):
        leaked = sorted(set(mapped[keep]) & set(DEFAULT_HELD_OUT))
        if leaked:
            raise RG3LoadError(f'{tag}: held-out classes {leaked} appear in {entry.split} session')

    proposed_kept = original[keep].reset_index(drop=True)
    frame = flows[keep].reset_index(drop=True)
    frame['Label'] = mapped[keep].to_numpy()
    stamps = pd.to_datetime(frame['timestamp'], format='ISO8601', utc=True).dt.tz_localize(None)
    frame['timestamp'] = stamps.dt.strftime(RG3_TIMESTAMP_FORMAT)
    pairs = frame[['src_ip', 'dst_ip']].drop_duplicates()
    lookup = {(s, d): devices.device_for(s, d) for s, d in zip(pairs['src_ip'], pairs['dst_ip'], strict=True)}
    frame['device_id'] = [lookup[p] for p in zip(frame['src_ip'], frame['dst_ip'], strict=True)]
    frame['session_id'] = tag
    frame['provenance'] = proposed_kept.where(proposed_kept.str.startswith('quarantine:'), 'supported')
    return frame, dropped


def _active_session_dir(data_root: Path, entry: SessionEntry) -> Path:
    pattern = re.compile(rf'^\d{{8}}T\d{{6}}Z-{re.escape(entry.tag)}$')
    active_root = data_root / 'active'
    found = [p for p in active_root.iterdir() if p.is_dir() and pattern.match(p.name)] if active_root.is_dir() else []
    if len(found) != 1:
        raise RG3LoadError(f'{entry.tag}: expected exactly one active folder under {active_root}, found {len(found)}')
    return found[0]


def _read_gt(data_root: Path, entry: SessionEntry) -> pd.DataFrame:
    """Ground-truth attempts of one stream session: one row per logged attempt, labels canonical."""
    tag = entry.tag
    logs_dir = _active_session_dir(data_root, entry) / 'logs'
    files = sorted(logs_dir.glob('*_GT.csv'))
    if not files:
        raise RG3LoadError(f'{tag}: no *_GT.csv in {logs_dir}')
    parts = []
    for path in files:
        part = pd.read_csv(path)
        missing = [c for c in GT_SOURCE_COLUMNS if c not in part.columns]
        if missing:
            raise RG3LoadError(f'{tag}: {path.name} lacks columns {missing}')
        parts.append(part[list(GT_SOURCE_COLUMNS)])
    gt = pd.concat(parts, ignore_index=True)
    gt['label'] = [_canonical(label, tag) for label in gt['label']]
    gt['start_unix'] = gt['start_unix'].astype(float)
    gt['end_unix'] = gt['end_unix'].astype(float)
    gt.insert(0, 'tag', tag)
    return gt


def _gt_report(gt: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Held-out attempt counts per tag, and per tag and device those whose device has no flow in that session."""
    held = gt[gt['label'].isin(DEFAULT_HELD_OUT)]
    flows = pd.concat([frames[split] for split in GT_SPLITS], ignore_index=True)
    attempts: dict[str, int] = {}
    unmatched: dict[str, dict[str, int]] = {}
    for tag, group in held.groupby('tag', sort=False):
        attempts[tag] = len(group)
        seen = set(flows.loc[flows['session_id'] == tag, 'device_id']) if len(flows) else set()
        missing = group.loc[~group['device'].isin(seen), 'device'].value_counts()
        unmatched[tag] = {str(device): int(n) for device, n in missing.items()}
    return attempts, unmatched


def load_rg3(manifest: RG3Manifest | None = None, devices: DeviceMap | None = None) -> RG3Load:
    """Load every non-pending manifest session, joined to its newest named review."""
    manifest = manifest if manifest is not None else load_manifest()
    devices = devices if devices is not None else load_device_map()
    frames: dict[str, pd.DataFrame] = {}
    dropped: dict[str, dict[str, int]] = {}
    for split in LOADED_SPLITS:
        parts = []
        for entry in manifest.sessions_in(split):
            frame, drops = _read_session(manifest.data_root, entry, devices)
            parts.append(frame)
            dropped[entry.tag] = drops
        if parts:
            columns = list(parts[0].columns)
            if any(list(p.columns) != columns for p in parts):
                raise RG3LoadError(f'{split}: sessions have differing flow CSV columns')
            frames[split] = pd.concat(parts, ignore_index=True)
        else:
            frames[split] = pd.DataFrame()
    columns = next((list(f.columns) for f in frames.values() if len(f.columns)), None)
    if columns is not None:
        frames = {k: (f if len(f.columns) else pd.DataFrame(columns=columns)) for k, f in frames.items()}
    gt_parts = [_read_gt(manifest.data_root, entry) for split in GT_SPLITS for entry in manifest.sessions_in(split)]
    gt = pd.concat(gt_parts, ignore_index=True) if gt_parts else _empty_gt()
    gt_attempts, unmatched_gt = _gt_report(gt, frames)
    stream_entries = [entry for split in GT_SPLITS for entry in manifest.sessions_in(split)]
    class_counts = {split: dict(Counter(f['Label'])) if 'Label' in f else {} for split, f in frames.items()}
    seen = {cls for counts in class_counts.values() for cls in counts}
    absent = tuple(c for c in (*KNOWN_CLASSES, *DEFAULT_HELD_OUT) if c not in seen)
    report = RG3Report(
        dropped=dropped,
        class_counts=class_counts,
        absent_classes=absent,
        pending_tags=tuple(s.tag for s in manifest.sessions_in('pending')),
        provisional_tags=manifest.provisional_tags,
        gt_attempts=gt_attempts,
        unmatched_gt=unmatched_gt,
    )
    return RG3Load(
        frames=frames,
        report=report,
        gt=gt,
        change_points=_change_points_frame(stream_entries),
        session_days={entry.tag: entry.day for entry in stream_entries if entry.day},
    )


def load_rg3_preset(preset: DatasetPreset) -> RG3Load:
    """Load RG3 from the manifest the preset's path names."""
    return load_rg3(load_manifest(preset.resolved_path))


def rg3_data_root(preset: DatasetPreset) -> Path:
    """Data root named by the preset's manifest."""
    return load_manifest(preset.resolved_path).data_root


def split_rg3_sessions(data: RG3Load, preset: DatasetPreset, seed: int) -> SplitResult:
    """Manifest split: train -> train, calibration -> val, known_eval + heldout_eval -> stream; the seed is unused."""
    stream = [data.frames[k] for k in ('known_eval', 'heldout_eval') if len(data.frames[k])]
    return SplitResult(
        train=data.frames['train'],
        val=data.frames['calibration'],
        stream=pd.concat(stream, ignore_index=True) if stream else data.frames['known_eval'],
        val_strategy='session',
        gt_windows=data.gt if stream else None,
    )


def describe_rg3(data: RG3Load) -> dict[str, object]:
    """Config fields recording provisional sessions and the loader report."""
    return {
        'provisional': bool(data.report.provisional_tags),
        'provisional_sessions': list(data.report.provisional_tags),
        'loader_report': dataclasses.asdict(data.report),
        'loader_report_lines': data.format_report(),
    }
