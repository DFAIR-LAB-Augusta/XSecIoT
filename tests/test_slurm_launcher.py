import os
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


def test_defaults_and_gpu_only_for_llm_and_sweep():
    out = {p: lines(dry_run(p))[0] for p in ['study-a', 'study-c-llm', 'binary-sweep']}
    for cmd in out.values():
        assert '--partition=batch' in cmd
        assert '--cpus-per-task=10' in cmd
        assert '--mem=64G' in cmd
        assert 'logs/slurm/%x_%A_%a.out' in cmd
    assert '--gres=gpu:1' not in out['study-a']
    assert '--time=06:00:00' in out['study-a']
    assert '--gres=gpu:1' in out['study-c-llm']
    assert '--time=24:00:00' in out['study-c-llm']
    assert '--gres=gpu:1' in out['binary-sweep']
    assert '--time=7-00:00:00' in out['binary-sweep']
    assert '--array' not in out['binary-sweep']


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


def run_job(tmp_path, job, profile, run_prefix, seeds, task_id, *job_args):
    stubs = tmp_path / 'stubs'
    stubs.mkdir(exist_ok=True)
    argv_file = tmp_path / 'uv_argv.txt'
    uv = stubs / 'uv'
    uv.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > {shlex.quote(str(argv_file))}\n')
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
