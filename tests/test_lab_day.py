import os
import shlex
import stat
import subprocess

from pathlib import Path

import pytest

LAB_DAY = Path(__file__).resolve().parents[1] / 'scripts' / 'slurm' / 'lab_day.sh'
PROFILES = ['study-a', 'study-b', 'study-c', 'study-c-llm', 'd2-sweep', 'tau-sweep', 'guarded-sweep']
MODELS = ['phi4-mini', 'olmo2-7b', 'granite33-8b', 'llama31-8b']


MANIFEST_READY = """schema = 1
[[session]]
tag = "a"
day = "2027-01-15"
change_points = [{unix = 1.0, kind = "benign"}]
[[session]]
tag = "b"
day = "2027-01-16"
"""


def run(*args, env=None, root=None):
    inherited = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith('SLURM_') and key != 'FIRCE_LLM_MODEL_ROOT'
    }
    full_env = {**inherited, **(env or {})}
    if root is not None:
        full_env['LAB_DAY_ROOT'] = str(root)
    return subprocess.run(
        ['bash', str(LAB_DAY), *args],
        capture_output=True,
        text=True,
        check=False,
        env=full_env,
    )


def sbatch_lines(result):
    return [line for line in result.stdout.splitlines() if line.startswith('sbatch ')]


def profile_of(line):
    return next(t for t in shlex.split(line) if t.startswith('--job-name=')).removeprefix('--job-name=xseciot-')


def test_bare_dry_run_submits_every_profile_once(tmp_path):
    result = run('--dry-run', root=tmp_path)
    assert result.returncode == 0
    lines = sbatch_lines(result)
    assert [profile_of(line) for line in lines] == PROFILES
    for line in lines:
        tokens = shlex.split(line)
        assert '--time=7-00:00:00' in tokens
        assert '17,42,67,92,117' in tokens
        assert not any(t.startswith('--dependency') for t in tokens)


def test_only_and_skip_narrow_the_set(tmp_path):
    only = run('--dry-run', '--only', 'a,b', root=tmp_path)
    assert [profile_of(x) for x in sbatch_lines(only)] == ['study-a', 'study-b']
    skip = run('--dry-run', '--skip', 'd2-sweep,tau-sweep,guarded-sweep,c-llm', root=tmp_path)
    assert [profile_of(x) for x in sbatch_lines(skip)] == ['study-a', 'study-b', 'study-c']


@pytest.mark.parametrize('flag', ['--only', '--skip'])
def test_unknown_profile_exits_nonzero(flag):
    result = run('--dry-run', flag, 'a,nonsense')
    assert result.returncode != 0
    assert 'nonsense' in result.stderr
    assert not sbatch_lines(result)


def warning_for(result, profile):
    return next((x for x in result.stdout.splitlines() if x.startswith(f'WARNING: {profile}:')), None)


def test_preflight_warns_per_profile_naming_missing_paths(tmp_path):
    result = run('--dry-run', root=tmp_path)
    assert result.returncode == 0
    assert len(sbatch_lines(result)) == 7
    for profile in ['study-a', 'study-b', 'study-c']:
        line = warning_for(result, profile)
        for path in ['configs/rg3/sessions.toml', 'configs/rg3/devices_vlan30.toml', 'datasets/RG3']:
            assert path in line
    llm = warning_for(result, 'study-c-llm')
    for model in MODELS:
        assert f'models/{model}' in llm
    d2 = warning_for(result, 'd2-sweep')
    for path in [
        'datasets/CETrain/combined_data.csv',
        'datasets/UNSW_NB15/NF-UNSW-NB15-v3.csv',
        'datasets/CIC_UNSW/NF-CICIDS2018-v3.csv',
        'datasets/CEFlows2/CEFlows2_merged.csv',
    ]:
        assert path in d2
    tau = warning_for(result, 'tau-sweep')
    assert 'datasets/CETrain/combined_data.csv' in tau
    assert 'datasets/CEFlows2/CEFlows2_merged.csv' in tau
    assert 'UNSW' not in tau


def test_preflight_honours_llm_model_root_and_stays_quiet_when_present(tmp_path):
    root = tmp_path / 'root'
    for rel in ['configs/rg3/sessions.toml', 'configs/rg3/devices_vlan30.toml']:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).touch()
    (root / 'configs/rg3/sessions.toml').write_text(MANIFEST_READY)
    (root / 'datasets/RG3').mkdir(parents=True)
    models = tmp_path / 'models'
    result = run('--dry-run', '--only', 'a,c-llm', root=root, env={'FIRCE_LLM_MODEL_ROOT': str(models)})
    assert warning_for(result, 'study-a') is None
    assert all(f'{models}/{m}' in warning_for(result, 'study-c-llm') for m in MODELS)
    for m in MODELS:
        (models / m).mkdir(parents=True)
    result = run('--dry-run', '--only', 'a,c-llm', root=root, env={'FIRCE_LLM_MODEL_ROOT': str(models)})
    assert 'WARNING' not in result.stdout


def stub_sbatch(tmp_path, fail_on):
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    counter = tmp_path / 'calls'
    stub = bindir / 'sbatch'
    stub.write_text(
        '#!/usr/bin/env bash\n'
        f'echo x >> {counter}\n'
        f'n=$(wc -l < {counter})\n'
        f'[ "$n" -eq {fail_on} ] && {{ echo "sbatch: error: stub failure" >&2; exit 1; }}\n'
        'echo "Submitted batch job $n"\n'
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return bindir, counter


def test_failed_submission_stops_and_names_unsubmitted_profiles(tmp_path):
    bindir, counter = stub_sbatch(tmp_path, fail_on=3)
    result = run('--only', 'a,b,c,c-llm', root=tmp_path, env={'PATH': f'{bindir}:{os.environ["PATH"]}'})
    assert result.returncode != 0
    assert len(counter.read_text().splitlines()) == 3
    assert 'not submitted: study-c study-c-llm' in result.stderr
    for done in ['study-a', 'study-b']:
        assert f'not submitted: {done}' not in result.stderr


def manifest_root(tmp_path, body):
    root = tmp_path / 'root'
    for rel in ['configs/rg3/devices_vlan30.toml']:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).touch()
    (root / 'configs/rg3/sessions.toml').write_text(body)
    (root / 'datasets/RG3').mkdir(parents=True)
    return root


def test_study_a_warns_without_benign_change_point_or_second_day(tmp_path):
    root = manifest_root(tmp_path, 'schema = 1\n[[session]]\ntag = "a"\nday = "2027-01-15"\n')
    result = run('--dry-run', '--only', 'a', root=root)
    assert result.returncode == 0
    assert 'WARNING: study-a: no benign change-point session (#213): add change_points' in result.stdout
    assert (
        'WARNING: study-a: one capture day: slide-69 day variance needs sessions on two or more days' in result.stdout
    )
    assert len(sbatch_lines(result)) == 1


def test_study_a_day_and_benign_warnings_clear_with_a_ready_manifest(tmp_path):
    result = run('--dry-run', '--only', 'a', root=manifest_root(tmp_path, MANIFEST_READY))
    assert result.returncode == 0
    assert 'WARNING' not in result.stdout


def test_other_profiles_skip_the_manifest_warnings(tmp_path):
    result = run('--dry-run', '--only', 'b', root=manifest_root(tmp_path, 'schema = 1\n'))
    assert 'benign' not in result.stdout


def test_guarded_sweep_is_the_d2_grid_with_guarded_flag(tmp_path):
    result = run('--dry-run', '--only', 'guarded-sweep', root=tmp_path)
    assert result.returncode == 0
    (line,) = sbatch_lines(result)
    tokens = shlex.split(line)
    for token in ['--array=0-14%3', '--gres=gpu:1', '--cpus-per-task=10', '--mem=64G']:
        assert token in tokens
    job = (LAB_DAY.parent / 'job.sbatch').read_text()
    block = job.split('  d2-sweep|guarded-sweep)\n', 1)[1].split(';;', 1)[0]
    assert 'D2_SOURCES[$((TASK / ${#SEEDS[@]}))]' in block
    assert 'SEEDS[$((TASK % ${#SEEDS[@]}))]' in block
    assert 'WORKDIR="datasets/RG3_derived/sim_runs/$PROFILE-$RUN_PREFIX/' in block
    assert '[[ "$PROFILE" == guarded-sweep ]] && GUARDED_ARGS=(--guarded)' in block
    assert '${GUARDED_ARGS[@]+"${GUARDED_ARGS[@]}"}' in block


def test_study_a_day_count_ignores_quoting(tmp_path):
    body = 'schema = 1\n[[session]]\ntag = "a"\nday = "2027-01-15"\n[[session]]\ntag = "b"\nday = 2027-01-15\n'
    result = run('--dry-run', '--only', 'a', root=manifest_root(tmp_path, body))
    assert 'WARNING: study-a: one capture day' in result.stdout


def test_run_sim_guarded_skips_the_none_ce_type(tmp_path):
    stubs = tmp_path / 'stubs'
    stubs.mkdir()
    calls = tmp_path / 'uv_calls.txt'
    uv = stubs / 'uv'
    uv.write_text(f'#!/usr/bin/env bash\necho "$*" >> {shlex.quote(str(calls))}\n')
    uv.chmod(0o755)
    run_sim = LAB_DAY.parents[1] / 'run_sim.sh'
    env = {'PATH': f'{stubs}:{os.environ["PATH"]}', 'UV': str(uv)}
    result = subprocess.run(
        ['bash', str(run_sim), '--guarded'], capture_output=True, text=True, check=False, env=env, cwd=tmp_path
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in calls.read_text().splitlines() if line.startswith('run firce ')]
    assert len(lines) == 300
    ce_types = {shlex.split(line)[shlex.split(line).index('--ceType') + 1] for line in lines}
    assert ce_types == {'ice', 'approx_cce', 'cce', 'approx_tce'}
    assert all('--guarded' in shlex.split(line) for line in lines)
