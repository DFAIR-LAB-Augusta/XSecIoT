"""Dataset presets for the Direction 3 experiment driver."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from firce.classes import DEFAULT_HELD_OUT

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from firce.experiments.split import SplitResult

REPO_ROOT = Path(__file__).resolve().parents[3]
RG3_TIMESTAMP_FORMAT = '%Y-%m-%d %H:%M:%S.%f'


@dataclass(frozen=True)
class LoadedDataset:
    """What a preset loader returns: the data its splitter and describe hooks take, plus change points and session days."""

    data: Any
    change_points: pd.DataFrame | None = None
    session_days: dict[str, str] | None = None


@dataclass(frozen=True)
class DatasetPreset:
    """Dataset location and column conventions for an experiment run."""

    name: str
    path: str
    label_column: str
    held_out: tuple[str, ...]
    timestamp_format: str
    device_column: str
    loader: Callable[[DatasetPreset], LoadedDataset] | None = None
    splitter: Callable[[Any, DatasetPreset, int], SplitResult] | None = None
    describe: Callable[[Any], dict[str, Any]] | None = None
    protected_root: Callable[[DatasetPreset], Path] | None = None

    @property
    def resolved_path(self) -> Path:
        """Dataset path resolved against the repository root, independent of the cwd."""
        return REPO_ROOT / self.path


def _rg3_loader(preset: DatasetPreset) -> LoadedDataset:
    from firce.experiments.rg3 import load_rg3_preset

    loaded = load_rg3_preset(preset)
    return LoadedDataset(data=loaded, change_points=loaded.change_points, session_days=loaded.session_days)


def _rg3_splitter(data: Any, preset: DatasetPreset, seed: int) -> SplitResult:
    from firce.experiments.rg3 import split_rg3_sessions

    return split_rg3_sessions(data, preset, seed)


def _rg3_describe(data: Any) -> dict[str, Any]:
    from firce.experiments.rg3 import describe_rg3

    return describe_rg3(data)


def _rg3_protected_root(preset: DatasetPreset) -> Path:
    from firce.experiments.rg3 import rg3_data_root

    return rg3_data_root(preset)


PRESETS: dict[str, DatasetPreset] = {
    'dfair': DatasetPreset(
        name='dfair',
        path='datasets/DFAIR/combined_data_with_okpVacc_modified.csv',
        label_column='Label',
        held_out=('HTTP_Flood',),
        timestamp_format='%d-%m-%Y %H:%M',
        device_column='device_id',
    ),
    'rg3': DatasetPreset(
        name='rg3',
        path='configs/rg3/sessions.toml',
        label_column='Label',
        held_out=DEFAULT_HELD_OUT,
        timestamp_format=RG3_TIMESTAMP_FORMAT,
        device_column='device_id',
        loader=_rg3_loader,
        splitter=_rg3_splitter,
        describe=_rg3_describe,
        protected_root=_rg3_protected_root,
    ),
}
