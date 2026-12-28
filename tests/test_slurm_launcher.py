import os
import re
import shlex
import subprocess

from pathlib import Path

import pytest

SUBMIT = Path(__file__).resolve().parents[1] / 'scripts' / 'slurm' / 'submit.sh'
JOB = SUBMIT.with_name('job.sbatch')
PRIMARY = '--modelVariant feedforward --useMLP --ceType ice'


def dry_run(*args, env=None):
    return subprocess.run(
        ['bash', str(SUBMIT), '--dry-run', *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def lines(result):
    return result.stdout.strip().splitlines()


def test_unknown_profile_exits_nonzero_with_usage():
    result = dry_run('nonsense')
    assert result.returncode != 0
    assert 'usage' in result.stderr


def test_no_profile_exits_nonzero():
    assert dry_run().returncode != 0


@pytest.mark.parametrize(
    ['profile', 'flags'],
    [
        ['study-a', ''],
        ['study-b', '--studyB --studyBExplainer both'],
        ['study-c', '--studyB --studyBExplainer both --studyC'],
        [
            'study-c-llm',
            '--studyC --noveltyLlmModels phi4-mini olmo2-7b granite33-8b llama31-8b '
            '--noveltyPromptStrategies zero_shot few_shot cot',
        ],
    ],
)
def test_seed_profiles_match_make_targets(profile, flags):
    result = dry_run(profile)
    assert result.returncode == 0
    (cmd,) = lines(result)
    assert '--array=0-4%3' in cmd
    assert PRIMARY in cmd
    assert '--preset rg3' in cmd
    assert flags in cmd


def test_defaults_and_gpu_only_for_llm_and_sweeps():
    out = {p: lines(dry_run(p))[0] for p in ['study-a', 'study-c-llm', 'd2-sweep', 'tau-sweep']}
    for cmd in out.values():
        assert '--partition=batch' in cmd
        assert '--cpus-per-task=10' in cmd
        assert '--mem=64G' in cmd
        assert 'logs/slurm/%x_%A_%a.out' in cmd
    assert '--gres=gpu:1' not in out['study-a']
    assert '--gres=gpu:1' in out['study-c-llm']
    assert '--gres=gpu:1' in out['d2-sweep']
    assert '--gres=gpu:1' in out['tau-sweep']
    for cmd in out.values():
        assert '--time=7-00:00:00' in cmd


@pytest.mark.parametrize(
    ['profile', 'array'],
    [['d2-sweep', '--array=0-14%3'], ['tau-sweep', '--array=0-24%3']],
)
def test_sweep_profiles_are_one_gpu_array(profile, array):
    result = dry_run(profile)
    assert result.returncode == 0
    (cmd,) = lines(result)
    assert array in cmd
    assert '--gres=gpu:1' in cmd


def sweep_list(name):
    text = SUBMIT.with_name('sweep_values.sh').read_text()
    match = re.search(rf'^{name}=\(([^)]*)\)', text, re.MULTILINE)
    assert match, name
    return match.group(1).split()


@pytest.mark.parametrize(
    ['seeds', 'seed_args'],
    [[5, []], [2, ['--seeds', '1', '2']]],
)
@pytest.mark.parametrize(['profile', 'values'], [['d2-sweep', 'D2_SOURCES'], ['tau-sweep', 'TAU_DRIFT']])
def test_sweep_array_sizes_match_shared_lists(profile, values, seeds, seed_args):
    (cmd,) = lines(dry_run(*seed_args, profile))
    upper = len(sweep_list(values)) * seeds - 1
    assert f'--array=0-{upper}%3' in cmd


def test_every_profile_has_seven_day_limit():
    for profile in ['study-a', 'study-b', 'study-c', 'study-c-llm', 'd2-sweep', 'tau-sweep']:
        (cmd,) = lines(dry_run(profile))
        assert '--time=7-00:00:00' in cmd
    (cmd,) = lines(dry_run('custom', '--', '--preset', 'rg3'))
    assert '--time=7-00:00:00' in cmd


def test_binary_sweep_is_retired():
    result = dry_run('binary-sweep')
    assert result.returncode != 0
    assert 'unknown profile' in result.stderr


def test_env_overrides():
    env = {
        'PATH': '/usr/bin:/bin',
        'SLURM_PARTITION': 'gpu',
        'SLURM_CPUS': '4',
        'SLURM_MEM': '32G',
        'SLURM_TIME': '01:00:00',
    }
    (cmd,) = lines(dry_run('study-a', env=env))
    assert '--partition=gpu' in cmd
    assert '--cpus-per-task=4' in cmd
    assert '--mem=32G' in cmd
    assert '--time=01:00:00' in cmd


def test_multiple_profiles_one_call():
    result = dry_run('study-a', 'study-b')
    assert result.returncode == 0
    assert len(lines(result)) == 2


def test_seeds_set_array_size_and_csv():
    (cmd,) = lines(dry_run('--seeds', '1', '2', 'study-a'))
    assert '--array=0-1%3' in cmd
    assert '1,2' in shlex.split(cmd)


def test_run_prefix_is_passed_for_resume():
    (cmd,) = lines(dry_run('--runPrefix', 'mine', 'study-c-llm'))
    assert ' mine ' in cmd


def test_custom_passes_args_and_gpu():
    (cmd,) = lines(dry_run('--gpu', 'custom', '--', '--preset', 'rg3', '--studyB'))
    assert '--gres=gpu:1' in cmd
    assert '--preset rg3 --studyB' in cmd
    (cpu,) = lines(dry_run('custom', '--', '--preset', 'rg3'))
    assert '--gres' not in cpu


def test_custom_without_args_fails():
    assert dry_run('custom').returncode != 0


def test_job_script_is_portable():
    text = JOB.read_text()
    assert '/home/' not in text
    assert 'SLURM_SUBMIT_DIR' in text
    assert 'XSECIOT_ROOT' in text
    assert 'SLURM_ARRAY_TASK_ID' in text
    assert '--runId' in text
    assert 'HF_HUB_OFFLINE=1' in text
    assert 'TRANSFORMERS_OFFLINE=1' in text
    assert 'OMP_NUM_THREADS' in text
    assert 'uv run python -m firce.experiments' in text
    assert 'bash scripts/run_sim.sh' in text
    assert 'binary-sweep' not in text


def run_job(tmp_path, job, profile, run_prefix, seeds, task_id, *job_args):
    scripts = tmp_path / 'scripts'
    if not scripts.exists():
        scripts.symlink_to(SUBMIT.parents[1])
    stubs = tmp_path / 'stubs'
    stubs.mkdir(exist_ok=True)
    argv_file = tmp_path / 'uv_argv.txt'
    uv = stubs / 'uv'
    calls_file = tmp_path / 'uv_calls.txt'
    uv.write_text(
        '#!/usr/bin/env bash\n'
        f'printf "%s\\n" "$@" > {shlex.quote(str(argv_file))}\n'
        f'echo "$PWD|$*" >> {shlex.quote(str(calls_file))}\n'
    )
    nvidia = stubs / 'nvidia-smi'
    nvidia.write_text('#!/usr/bin/env bash\nexit 0\n')
    uv.chmod(0o755)
    nvidia.chmod(0o755)
    env = {
        'PATH': f'{stubs}:{os.environ["PATH"]}',
        'XSECIOT_ROOT': str(tmp_path),
        'SLURM_SUBMIT_DIR': str(tmp_path),
        'SLURM_ARRAY_TASK_ID': str(task_id),
    }
    result = subprocess.run(
        ['bash', str(job), profile, run_prefix, seeds, '--', *job_args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    argv = argv_file.read_text().splitlines() if argv_file.exists() else None
    return result, argv


def test_job_study_c_llm_passes_seed_and_run_id(tmp_path):
    result, argv = run_job(
        tmp_path, JOB, 'study-c-llm', 'study-c-llm-20261221', '17,42,67', 1, '--preset', 'rg3', '--studyC'
    )
    assert result.returncode == 0, result.stderr
    assert argv == [
        'run',
        'python',
        '-m',
        'firce.experiments',
        '--seeds',
        '42',
        '--runId',
        'study-c-llm-20261221-seed42',
        '--preset',
        'rg3',
        '--studyC',
    ]


def test_job_study_a_passes_seed_without_run_id(tmp_path):
    result, argv = run_job(tmp_path, JOB, 'study-a', 'study-a-20261221', '17,42,67', 2, '--preset', 'rg3')
    assert result.returncode == 0, result.stderr
    assert argv == ['run', 'python', '-m', 'firce.experiments', '--seeds', '67', '--preset', 'rg3']
    assert '--runId' not in argv


RUN_SIM = SUBMIT.parents[1] / 'run_sim.sh'
SOURCES = ['dfair', 'unsw', 'cic']
TAUS = ['0.0', '0.1', '0.25', '0.5', '0.75']
SEEDS = ['17', '42', '67', '92', '117']


def firce_stub(tmp_path):
    """A uv stub that appends 'cwd|argv' for each call to a log file."""
    stubs = tmp_path / 'stubs'
    stubs.mkdir(exist_ok=True)
    calls = tmp_path / 'uv_calls.txt'
    uv = stubs / 'uv'
    uv.write_text(f'#!/usr/bin/env bash\necho "$PWD|$*" >> {shlex.quote(str(calls))}\n')
    nvidia = stubs / 'nvidia-smi'
    nvidia.write_text('#!/usr/bin/env bash\nexit 0\n')
    uv.chmod(0o755)
    nvidia.chmod(0o755)
    return stubs, calls


def firce_calls(calls):
    if not calls.exists():
        return []
    parsed = [line.split('|', 1) for line in calls.read_text().splitlines()]
    return [(cwd, shlex.split(argv)) for cwd, argv in parsed if argv.startswith('run firce ')]


def run_sim(tmp_path, *args):
    stubs, calls = firce_stub(tmp_path)
    env = {'PATH': f'{stubs}:{os.environ["PATH"]}', 'UV': str(stubs / 'uv')}
    result = subprocess.run(
        ['bash', str(RUN_SIM), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        cwd=tmp_path,
    )
    return result, firce_calls(calls)


def test_run_sim_without_args_keeps_375_run_protocol(tmp_path):
    result, calls = run_sim(tmp_path)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 375
    datasets = {argv[2] for _, argv in calls}
    assert datasets == {
        'datasets/CETrain/combined_data.csv',
        'datasets/UNSW_NB15/NF-UNSW-NB15-v3.csv',
        'datasets/CIC_UNSW/NF-CICIDS2018-v3.csv',
    }
    assert {argv[argv.index('--seed') + 1] for _, argv in calls} == set(SEEDS)
    assert {argv[argv.index('--ceType') + 1] for _, argv in calls} == {
        'ice',
        'approx_cce',
        'cce',
        'approx_tce',
        'none',
    }
    assert all('--driftThreshold' not in argv for _, argv in calls)
    assert {cwd for cwd, _ in calls} == {str(tmp_path)}


def test_run_sim_source_and_seed_runs_one_slice(tmp_path):
    result, calls = run_sim(tmp_path, '--source', 'unsw', '--seed', '42')
    assert result.returncode == 0, result.stderr
    assert len(calls) == 25
    for _, argv in calls:
        assert argv[2] == 'datasets/UNSW_NB15/NF-UNSW-NB15-v3.csv'
        assert argv[argv.index('--seed') + 1] == '42'
        assert '--unsw' in argv


def test_run_sim_tau_slice_passes_drift_threshold(tmp_path):
    result, calls = run_sim(tmp_path, '--source', 'dfair', '--seed', '17', '--tau', '0.25')
    assert result.returncode == 0, result.stderr
    ((_, argv),) = calls
    assert argv[argv.index('--driftThreshold') + 1] == '0.25'
    assert argv[argv.index('--ceType') + 1] == 'ice'
    assert argv[argv.index('--modelVariant') + 1] == 'feedforward'
    assert '--useMLP' in argv
    assert '--unsw' not in argv


def test_run_sim_rejects_unknown_source(tmp_path):
    result, calls = run_sim(tmp_path, '--source', 'nope')
    assert result.returncode != 0
    assert calls == []


def sweep_tasks(tmp_path, profile, prefix, count):
    """Drive job.sbatch over every array task id; return (task id, firce calls) for each."""
    seeds = ','.join(SEEDS)
    tasks = []
    for task_id in range(count):
        (tmp_path / 'uv_calls.txt').unlink(missing_ok=True)
        result, _ = run_job(tmp_path, JOB, profile, prefix, seeds, task_id)
        assert result.returncode == 0, result.stderr
        tasks.append((task_id, firce_calls(tmp_path / 'uv_calls.txt')))
    return tasks


def test_d2_sweep_tasks_cover_each_source_seed_once(tmp_path):
    tasks = sweep_tasks(tmp_path, 'd2-sweep', '20261221-093000', 15)
    covered = []
    for _, calls in tasks:
        assert len(calls) == 25
        pairs = {(argv[2].split('/')[-2], argv[argv.index('--seed') + 1]) for _, argv in calls}
        assert len(pairs) == 1
        covered.extend(pairs)
    expected = {(dataset, seed) for dataset in ['CETrain', 'UNSW_NB15', 'CIC_UNSW'] for seed in SEEDS}
    assert len(covered) == 15
    assert set(covered) == expected


def test_tau_sweep_tasks_cover_each_tau_seed_once(tmp_path):
    tasks = sweep_tasks(tmp_path, 'tau-sweep', '20261221-093000', 25)
    covered = []
    for _, calls in tasks:
        ((_, argv),) = calls
        assert argv[argv.index('--modelVariant') + 1] == 'feedforward'
        assert '--useMLP' in argv
        assert argv[argv.index('--ceType') + 1] == 'ice'
        assert argv[2] == f'{tmp_path}/datasets/CETrain/combined_data.csv'
        covered.append((argv[argv.index('--driftThreshold') + 1], argv[argv.index('--seed') + 1]))
    assert len(covered) == 25
    assert set(covered) == {(tau, seed) for tau in TAUS for seed in SEEDS}


@pytest.mark.parametrize(['profile', 'count'], [['d2-sweep', 15], ['tau-sweep', 25]])
def test_sweep_tasks_run_firce_in_distinct_workdirs(tmp_path, profile, count):
    tasks = sweep_tasks(tmp_path, profile, '20261221-093000', count)
    base = tmp_path / 'datasets' / 'RG3_derived' / 'sim_runs'
    workdirs = []
    for _, calls in tasks:
        cwds = {cwd for cwd, _ in calls}
        assert len(cwds) == 1
        (cwd,) = cwds
        assert Path(cwd).is_relative_to(base)
        assert profile in cwd
        assert '20261221-093000' in cwd
        workdirs.append(cwd)
    assert len(set(workdirs)) == count
    for cwd in workdirs:
        assert Path(cwd).is_dir()


def test_sweep_workdir_names_source_seed_and_tau(tmp_path):
    d2 = sweep_tasks(tmp_path, 'd2-sweep', 'p', 15)
    assert d2[0][1][0][0].endswith('/d2-sweep-p/dfair_seed17')
    assert d2[14][1][0][0].endswith('/d2-sweep-p/cic_seed117')
    tau = sweep_tasks(tmp_path, 'tau-sweep', 'p', 25)
    assert tau[7][1][0][0].endswith('/tau-sweep-p/dfair_seed67_tau0.1')


def date_stub(tmp_path, stamp):
    stubs = tmp_path / f'date-{stamp}'
    stubs.mkdir()
    date = stubs / 'date'
    date.write_text(f'#!/usr/bin/env bash\necho {stamp}\n')
    date.chmod(0o755)
    return {'PATH': f'{stubs}:{os.environ["PATH"]}'}


@pytest.mark.parametrize('profile', ['d2-sweep', 'tau-sweep'])
def test_same_day_sweep_submits_get_distinct_workdirs(tmp_path, profile):
    prefixes = []
    for clock in ['20261222-090000', '20261222-090501']:
        (cmd,) = lines(dry_run(profile, env=date_stub(tmp_path, clock)))
        args = shlex.split(cmd)
        prefixes.append(args[args.index('scripts/slurm/job.sbatch') + 2])
    assert prefixes == ['20261222-090000', '20261222-090501']
    workdirs = []
    for index, prefix in enumerate(prefixes):
        root = tmp_path / f'root{index}'
        root.mkdir()
        ((_, calls),) = sweep_tasks(root, profile, prefix, 1)
        workdirs.append(Path(calls[0][0]).parent.name)
    assert workdirs == [f'{profile}-{prefix}' for prefix in prefixes]


def test_default_prefix_keeps_profile_for_non_sweeps(tmp_path):
    (cmd,) = lines(dry_run('study-c-llm', env=date_stub(tmp_path, '20261222-090000')))
    assert ' study-c-llm-20261222-090000 ' in cmd


@pytest.mark.parametrize('profile', ['d2-sweep', 'tau-sweep', 'guarded-sweep'])
def test_explicit_run_prefix_names_sweep_submit(profile):
    (cmd,) = lines(dry_run('--runPrefix', 'mine', profile))
    args = shlex.split(cmd)
    assert args[args.index('scripts/slurm/job.sbatch') + 2] == 'mine'


def test_run_sim_guarded_appends_flag_to_every_call(tmp_path):
    result, calls = run_sim(tmp_path, '--guarded')
    assert result.returncode == 0, result.stderr
    assert len(calls) == 300
    assert all('--guarded' in argv for _, argv in calls)
    assert {argv[argv.index('--ceType') + 1] for _, argv in calls} == {'ice', 'approx_cce', 'cce', 'approx_tce'}
    assert {argv[argv.index('--runNum') + 1] for _, argv in calls} == {'0', '1', '2', '3', '4'}


def test_guarded_sweep_tasks_run_guarded_in_their_own_workdirs(tmp_path):
    tasks = sweep_tasks(tmp_path, 'guarded-sweep', 'p', 15)
    assert tasks[0][1][0][0].endswith('/guarded-sweep-p/dfair_seed17')
    assert tasks[14][1][0][0].endswith('/guarded-sweep-p/cic_seed117')
    for _, calls in tasks:
        assert len(calls) == 20
        assert all('--guarded' in argv for _, argv in calls)
        assert all('none' not in argv for _, argv in calls)
