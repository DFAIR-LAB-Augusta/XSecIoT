"""RG3 session manifest and VLAN 30 IP-to-device list for the Direction 3 loader."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fnmatch import fnmatchcase
from pathlib import Path

import tomllib

from firce.experiments.presets import REPO_ROOT

SPLITS = ('train', 'calibration', 'known_eval', 'heldout_eval', 'pending')
CHANGE_POINT_KINDS = ('benign',)
SCHEMA = 1
DEFAULT_MANIFEST_PATH = REPO_ROOT / 'configs' / 'rg3' / 'sessions.toml'
DEFAULT_DEVICES_PATH = REPO_ROOT / 'configs' / 'rg3' / 'devices_vlan30.toml'


class ManifestError(ValueError):
    """The session manifest or device list is invalid."""


@dataclass(frozen=True)
class ChangePoint:
    """One logged change inside a session: unix time, kind, optional device scope and note."""

    unix: float
    kind: str
    device: str | None = None
    note: str = ''


@dataclass(frozen=True)
class SessionEntry:
    """One explicitly listed RG3 session."""

    tag: str
    split: str
    passive: str
    review: str | None = None
    provisional: bool = False
    note: str = ''
    day: str | None = None
    change_points: tuple[ChangePoint, ...] = ()


@dataclass(frozen=True)
class RG3Manifest:
    """Validated RG3 session manifest."""

    data_root: Path
    sessions: tuple[SessionEntry, ...]

    def sessions_in(self, split: str) -> tuple[SessionEntry, ...]:
        """Sessions assigned to one split, in manifest order."""
        if split not in SPLITS:
            raise ManifestError(f'unknown split {split!r}')
        return tuple(s for s in self.sessions if s.split == split)

    @property
    def provisional_tags(self) -> tuple[str, ...]:
        """Tags of sessions whose split assignment is provisional."""
        return tuple(s.tag for s in self.sessions if s.provisional)


@dataclass(frozen=True)
class DeviceMap:
    """VLAN 30 IP-to-device lookup."""

    devices: dict[str, str]
    infrastructure: dict[str, str]
    attacker_ips: frozenset[str]
    fallback: str = 'other'

    def device_for(self, src_ip: str, dst_ip: str) -> str:
        """CAPEX name of a listed device endpoint, else an infrastructure id, else the fallback."""
        for ip in (src_ip, dst_ip):
            if ip in self.devices:
                return self.devices[ip]
        for ip in (src_ip, dst_ip):
            if ip in self.infrastructure:
                return self.infrastructure[ip]
        return self.fallback


def _read_toml(path: Path) -> dict:
    with Path(path).open('rb') as handle:
        data = tomllib.load(handle)
    if data.get('schema') != SCHEMA:
        raise ManifestError(f'{path}: unsupported schema {data.get("schema")!r}, expected {SCHEMA}')
    return data


def _str_field(table: dict, key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise ManifestError(f'{where}: {key!r} must be a non-empty string')
    return value


def _read_day(raw: dict, where: str) -> str | None:
    day = raw.get('day')
    if day is None:
        return None
    try:
        return date.fromisoformat(day).isoformat() if isinstance(day, str) else date.fromisoformat(str(day)).isoformat()
    except ValueError:
        raise ManifestError(f'{where}: day {day!r} must be an ISO date (YYYY-MM-DD)') from None


def _read_change_points(raw: dict, where: str) -> tuple[ChangePoint, ...]:
    points = []
    for item in raw.get('change_points', []):
        if not isinstance(item, dict):
            raise ManifestError(f'{where}: change_points entries must be tables')
        kind = item.get('kind')
        if kind not in CHANGE_POINT_KINDS:
            raise ManifestError(f'{where}: change point kind {kind!r} must be one of {CHANGE_POINT_KINDS}')
        unix = item.get('unix')
        if isinstance(unix, bool) or not isinstance(unix, (int, float)):
            raise ManifestError(f'{where}: change point unix {unix!r} must be a number')
        device = item.get('device')
        if device is not None and (not isinstance(device, str) or not device):
            raise ManifestError(f'{where}: change point device must be a non-empty string')
        points.append(ChangePoint(unix=float(unix), kind=kind, device=device, note=str(item.get('note', ''))))
    return tuple(points)


def load_manifest(path: Path | str | None = None) -> RG3Manifest:
    """Load and validate the session manifest; defaults to configs/rg3/sessions.toml."""
    path = Path(path) if path is not None else DEFAULT_MANIFEST_PATH
    data = _read_toml(path)
    data_root = Path(_str_field(data, 'data_root', str(path)))
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    excluded = data.get('excluded', {}).get('names', [])
    seen_tags: set[str] = set()
    seen_passive: set[str] = set()
    sessions = []
    for raw in data.get('session', []):
        tag = _str_field(raw, 'tag', f'{path} [[session]]')
        where = f'{path} session {tag!r}'
        split = _str_field(raw, 'split', where)
        passive = _str_field(raw, 'passive', where)
        if split not in SPLITS:
            raise ManifestError(f'{where}: unknown split {split!r}')
        review = raw.get('review')
        if split != 'pending' and not review:
            raise ManifestError(f'{where}: split {split!r} requires a review')
        provisional = raw.get('provisional', False)
        if not isinstance(provisional, bool):
            raise ManifestError(f'{where}: provisional must be a bool')
        for name in (tag, passive):
            if any(fnmatchcase(name, pattern) for pattern in excluded):
                raise ManifestError(f'{where}: {name!r} is excluded')
        if tag in seen_tags:
            raise ManifestError(f'{where}: tag listed twice')
        if passive in seen_passive:
            raise ManifestError(f'{where}: passive folder {passive!r} listed twice')
        seen_tags.add(tag)
        seen_passive.add(passive)
        sessions.append(
            SessionEntry(
                tag=tag,
                split=split,
                passive=passive,
                review=review or None,
                provisional=provisional,
                note=raw.get('note', ''),
                day=_read_day(raw, where),
                change_points=_read_change_points(raw, where),
            )
        )
    return RG3Manifest(data_root=data_root, sessions=tuple(sessions))


def load_device_map(path: Path | str | None = None) -> DeviceMap:
    """Load the VLAN 30 device list; defaults to configs/rg3/devices_vlan30.toml."""
    path = Path(path) if path is not None else DEFAULT_DEVICES_PATH
    data = _read_toml(path)
    devices: dict[str, str] = {}
    for raw in data.get('device', []):
        ip = _str_field(raw, 'ip', f'{path} [[device]]')
        if ip in devices:
            raise ManifestError(f'{path}: ip {ip!r} listed twice')
        devices[ip] = _str_field(raw, 'capex', f'{path} device {ip}')
    infrastructure: dict[str, str] = {}
    for raw in data.get('infrastructure', []):
        ip = _str_field(raw, 'ip', f'{path} [[infrastructure]]')
        if ip in devices or ip in infrastructure:
            raise ManifestError(f'{path}: ip {ip!r} listed twice')
        infrastructure[ip] = _str_field(raw, 'id', f'{path} infrastructure {ip}')
    attacker_ips = frozenset(data.get('attacker', {}).get('ips', []))
    if attacker_ips & (devices.keys() | infrastructure.keys()):
        raise ManifestError(f'{path}: attacker ip also listed as device or infrastructure')
    return DeviceMap(
        devices=devices,
        infrastructure=infrastructure,
        attacker_ips=attacker_ips,
        fallback=data.get('fallback', 'other'),
    )
