# firce.novelty.llm_models
"""
Pinned, offline model manifest for Study C LLM reports (#219).

configs/llm/models.toml maps a short name to a hub id, a commit SHA, a licence
and a dtype (FIRCE_LLM_MANIFEST points at another manifest). Weights live in <root>/<name>, where root is FIRCE_LLM_MODEL_ROOT
or <repo>/models, and are loaded offline at the pinned revision.

CLI:
    python -m firce.novelty.llm_models check-configs
    python -m firce.novelty.llm_models fetch <name> [<name> ...]
"""

import argparse
import os
import re
import sys

from dataclasses import dataclass
from pathlib import Path

import tomllib

_REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = _REPO_ROOT / 'configs' / 'llm' / 'models.toml'
MODEL_ROOT_ENV = 'FIRCE_LLM_MODEL_ROOT'
MANIFEST_ENV = 'FIRCE_LLM_MANIFEST'


@dataclass(frozen=True)
class ModelEntry:
    name: str
    hub_id: str
    revision: str
    licence: str
    dtype: str
    local_dir: Path


def model_root() -> Path:
    override = os.environ.get(MODEL_ROOT_ENV)
    return Path(override) if override else _REPO_ROOT / 'models'


def manifest_path() -> Path:
    override = os.environ.get(MANIFEST_ENV)
    return Path(override) if override else MANIFEST_PATH


def load_manifest(path: Path | None = None) -> dict[str, ModelEntry]:
    with open(path or manifest_path(), 'rb') as f:
        raw = tomllib.load(f)['models']
    root = model_root()
    entries = {}
    for name, fields in raw.items():
        revision = str(fields.get('revision', '')).strip()
        if not revision:
            raise ValueError(f'LLM model {name!r} has no pinned revision; set a commit SHA in the manifest')
        if not re.fullmatch(r'[0-9a-fA-F]{40}', revision):
            raise ValueError(f'LLM model {name!r} revision {revision!r} must be a 40-hex commit SHA')
        entries[name] = ModelEntry(
            name=name,
            hub_id=fields['hub_id'],
            revision=revision,
            licence=fields['licence'],
            dtype=fields['dtype'],
            local_dir=root / name,
        )
    return entries


def model_names(path: Path | None = None) -> list[str]:
    return list(load_manifest(path))


def get_model(name: str, path: Path | None = None) -> ModelEntry:
    manifest = load_manifest(path)
    if name not in manifest:
        raise ValueError(f'Unknown LLM model {name!r}; known names: {sorted(manifest)}')
    return manifest[name]


def check_configs(names: list[str] | None = None) -> bool:
    """Load each entry's config at its pinned revision without remote code; print ok/fail."""
    from transformers import AutoConfig

    all_ok = True
    for name in names or model_names():
        entry = get_model(name)
        try:
            AutoConfig.from_pretrained(entry.hub_id, revision=entry.revision or None, trust_remote_code=False)
            print(f'ok   {name} ({entry.hub_id}@{entry.revision[:8] or "unpinned"})')
        except Exception as exc:
            all_ok = False
            print(f'fail {name} ({entry.hub_id}): {type(exc).__name__}: {str(exc)[:200]}')
    return all_ok


def fetch(names: list[str]) -> None:
    """Download each model at its pinned revision into its local dir."""
    from huggingface_hub import snapshot_download

    for name in names:
        entry = get_model(name)
        snapshot_download(entry.hub_id, revision=entry.revision or None, local_dir=entry.local_dir)
        print(f'fetched {name} -> {entry.local_dir}')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='firce.novelty.llm_models')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('check-configs')
    fetch_parser = sub.add_parser('fetch')
    fetch_parser.add_argument('names', nargs='+')
    args = parser.parse_args(argv)
    if args.command == 'check-configs':
        return 0 if check_configs() else 1
    fetch(args.names)
    return 0


if __name__ == '__main__':
    sys.exit(main())
