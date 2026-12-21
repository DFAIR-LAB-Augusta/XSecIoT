import re

import pytest

from firce.novelty.llm_models import get_model, load_manifest, model_names

_EXPECTED = {
    'phi4-mini': 'microsoft/Phi-4-mini-instruct',
    'olmo2-7b': 'allenai/OLMo-2-1124-7B-Instruct',
    'granite33-8b': 'ibm-granite/granite-3.3-8b-instruct',
    'llama31-8b': 'meta-llama/Llama-3.1-8B-Instruct',
}


def test_manifest_has_four_pinned_models():
    manifest = load_manifest()
    assert {name: entry.hub_id for name, entry in manifest.items()} == _EXPECTED
    for entry in manifest.values():
        assert re.fullmatch(r'[0-9a-f]{40}', entry.revision)
        assert entry.licence
        assert entry.dtype


def test_local_dir_uses_env_root(monkeypatch, tmp_path):
    monkeypatch.setenv('FIRCE_LLM_MODEL_ROOT', str(tmp_path))
    assert get_model('phi4-mini').local_dir == tmp_path / 'phi4-mini'


def test_local_dir_defaults_to_repo_models(monkeypatch):
    monkeypatch.delenv('FIRCE_LLM_MODEL_ROOT', raising=False)
    local_dir = get_model('llama31-8b').local_dir
    assert local_dir.name == 'llama31-8b'
    assert local_dir.parent.name == 'models'


def test_unknown_name_lists_known_names():
    with pytest.raises(ValueError, match='phi4-mini') as excinfo:
        get_model('gpt-9')
    for name in model_names():
        assert name in str(excinfo.value)


@pytest.mark.parametrize(
    'revision_line',
    ['', 'revision = ""\n', 'revision = "   "\n', 'revision = "main"\n', 'revision = "abc1234"\n'],
    ids=['missing', 'empty', 'blank', 'branch', 'short-sha'],
)
def test_load_manifest_refuses_unpinned_revision(tmp_path, revision_line):
    manifest = tmp_path / 'models.toml'
    manifest.write_text(f'[models.tiny]\nhub_id = "local/tiny"\n{revision_line}licence = "mit"\ndtype = "float32"\n')
    with pytest.raises(ValueError, match='tiny') as excinfo:
        load_manifest(manifest)
    assert 'revision' in str(excinfo.value)


def test_load_manifest_accepts_full_commit_sha(tmp_path):
    sha = 'A1b2c3d4e5' * 4
    manifest = tmp_path / 'models.toml'
    manifest.write_text(
        f'[models.tiny]\nhub_id = "local/tiny"\nrevision = "{sha}"\nlicence = "mit"\ndtype = "float32"\n'
    )
    assert load_manifest(manifest)['tiny'].revision == sha
