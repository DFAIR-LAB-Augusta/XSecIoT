"""Dataclasses shared by the dataset presets, the splitters and the RG3 loader."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from firce.experiments.paths import REPO_ROOT

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pandas as pd


@dataclass(frozen=True)
class SplitResult:
    """Train, val and stream partitions plus how val was chosen ('block' or 'stratified') and, for RG3, the ground-truth attempts of the stream sessions."""

    train: pd.DataFrame
    val: pd.DataFrame
    stream: pd.DataFrame
    val_strategy: str = 'block'
    gt_windows: pd.DataFrame | None = None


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
