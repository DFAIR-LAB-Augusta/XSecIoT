"""Repository root and timestamp format shared by the experiment modules."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RG3_TIMESTAMP_FORMAT = '%Y-%m-%d %H:%M:%S.%f'
