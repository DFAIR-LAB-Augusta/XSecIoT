"""Tests for the multi-arm Study C LLM reports (#219): scoring, summary, resume and the command line."""

import json
import os
import subprocess
import sys

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from firce.experiments.study_bc import arm_name, run_llm_arms, score_study_c_records, summarize_study_c

LABELS = ['Benign', 'TCPAttack', 'UDPAttack', 'HTTPAttack']
FEATURES = ['flow_duration', 'tot_fwd_pkts', 'tot_bwd_pkts', 'totlen_fwd_pkts', 'totlen_bwd_pkts', 'flow_pkts_s']

KNOWN = ['Benign', 'PortScan']
TRUTH = ['PortScan', 'Benign', 'Held', 'Held']


def _answer(nearest, call, reasoning=None):
    data = {'summary': 'Odd flow.', 'suggested_label': 'odd', 'nearest_class': nearest, 'novelty_call': call}
    if reasoning:
        data = {'reasoning': reasoning, **data}
    return json.dumps(data)


class StubBackend:
    """Answers each generate call from a queue; no tokenizer, so outlines fails and the fallback path runs."""

    tokenizer = None
    model = None

    def __init__(self, answers):
        self.answers = list(answers)

    def generate(self, prompt, max_new_tokens=128):
        return self.answers.pop(0)


def _arms(*pairs):
    return [
        {
            'arm': arm_name(model, strategy),
            'model': model,
            'strategy': strategy,
            'hub_id': 'x',
            'revision': '',
            'dtype': 'f',
        }
        for model, strategy in pairs
    ]


def _inputs():
    explanations = [{'predicted_class': 'Benign', 'contributions': {'flow_duration': 1.0}} for _ in TRUTH]
    contexts = [{'max_softmax': 0.4, 'tau': 0.6, 'alpha': 0.3} for _ in TRUTH]
    return explanations, contexts


def _template(text='Nearest class: Benign\nNovelty call: known\n'):
    return {'raw_output': text}


def test_scores_and_summary_count_each_arm(tmp_path):
    explanations, contexts = _inputs()
    answers = [
        # zero_shot: right class on rows 0-1, wrong on 2-3; novelty right on rows 1-2
        _answer('PortScan', 'unknown'),
        _answer('Benign', 'known'),
        _answer('PortScan', 'unknown'),
        _answer('Benign', 'known'),
        # cot: rows 0-1 fully right, row 2 wrong class but right call, row 3 unparsable
        _answer('PortScan', 'known', 'r'),
        _answer('Benign', 'known', 'r'),
        _answer('PortScan', 'unknown', 'r'),
        'no json here',
    ]
    arms = _arms(('m1', 'zero_shot'), ('m1', 'cot'))
    reports = run_llm_arms(explanations, contexts, KNOWN, arms, tmp_path, lambda name: StubBackend(answers))
    records = [
        {'predicted_class': 'Benign', 'template_report': _template(), 'llm_report': None}
        | {'llm_reports': {arm: reports[arm][i] for arm in reports}}
        for i in range(len(TRUTH))
    ]
    stream = SimpleNamespace(y_true=TRUTH, device=['d0'] * 4, timestamp=[0.0] * 4, session_id=None)
    scored = score_study_c_records(records, range(4), stream, None, KNOWN, ['Held'])
    summary = summarize_study_c(scored, records)

    assert set(summary) == {'template', 'llm', 'consistency'}
    assert summary['template']['n_rows'] == 4
    zero, cot = summary['llm']['m1:zero_shot'], summary['llm']['m1:cot']
    assert zero['n_rows'] == cot['n_rows'] == 4
    assert zero['cls'] == {'correct': 2, 'incorrect': 2, 'unsupported': 0, 'not_claimed': 0}
    assert zero['nearest_class_accuracy'] == 0.5
    assert zero['novelty_call_accuracy'] == 0.5
    assert zero['n_parsed'] == 4
    assert zero['paths'] == {'fallback': 4}
    assert cot['cls'] == {'correct': 2, 'incorrect': 1, 'unsupported': 0, 'not_claimed': 1}
    assert cot['nearest_class_accuracy'] == pytest.approx(2 / 3)
    assert cot['novelty_call_accuracy'] == 1.0
    assert cot['n_parsed'] == 3
    assert cot['paths'] == {'fallback': 3, 'unparsed': 1}
    assert scored[0]['scores']['llm']['m1:zero_shot']['nearest_class_correct'] is True
    assert scored[3]['scores']['llm']['m1:cot']['nearest_class_correct'] is None


def test_summary_without_arms_has_no_llm():
    scored = [
        {
            'scores': {
                'template': {
                    'cls': 'correct',
                    'device': 'correct',
                    'timing': None,
                    'novelty_call_correct': True,
                    'nearest_class_correct': True,
                },
                'llm': None,
            },
            'attempt_span': None,
        }
    ]
    summary = summarize_study_c(scored)
    assert summary['llm'] is None
    assert summary['template']['nearest_class_accuracy'] == 1.0


def test_arms_resume_and_release_models(tmp_path, monkeypatch):
    explanations, contexts = _inputs()
    arms = _arms(('m1', 'zero_shot'), ('m1', 'cot'), ('m2', 'zero_shot'))
    loads = []
    released = []

    def factory(name):
        loads.append(name)
        return StubBackend([_answer('Benign', 'known')] * 20)

    monkeypatch.setattr('firce.experiments.study_bc._free_gpu_memory', lambda: released.append(len(loads)))

    first = run_llm_arms(explanations, contexts, KNOWN, arms, tmp_path, factory)
    assert loads == ['m1', 'm2']
    assert released == [1, 2]
    assert set(first) == {'m1:zero_shot', 'm1:cot', 'm2:zero_shot'}
    assert sorted(p.name for p in (tmp_path / 'study_c_llm').iterdir()) == [
        'm1__cot.jsonl',
        'm1__zero_shot.jsonl',
        'm2__zero_shot.jsonl',
    ]

    loads.clear()
    assert run_llm_arms(explanations, contexts, KNOWN, arms, tmp_path, factory) == first
    assert loads == []

    (tmp_path / 'study_c_llm' / 'm2__zero_shot.jsonl').unlink()
    second = run_llm_arms(explanations, contexts, KNOWN, arms, tmp_path, factory)
    assert loads == ['m2']
    assert set(second) == set(first)


def _make_csv(path, devices=3, n=600, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for device in range(devices):
        labels = rng.choice(LABELS, size=n, p=[0.4, 0.25, 0.25, 0.1])
        shift = np.array([LABELS.index(label) for label in labels], dtype=float)
        minutes = np.sort(rng.integers(0, 12 * 60, size=n))
        stamps = pd.to_datetime('2024-08-13') + pd.to_timedelta(minutes, unit='m')
        frame = pd.DataFrame({
            'device_id': device,
            'session_id': np.arange(n) + device * n,
            'src_ip': '10.0.0.1',
            'dst_ip': '10.0.0.2',
            'src_port': rng.integers(1024, 65535, size=n),
            'dst_port': rng.integers(1, 1024, size=n),
            'protocol': rng.integers(0, 2, size=n),
            'timestamp': stamps.strftime('%d-%m-%Y %H:%M'),
        })
        for i, name in enumerate(FEATURES):
            frame[name] = rng.random(n) * 10 + shift * (3 + i)
        frame['Label'] = labels
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)


def _save_tiny_checkpoint(path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=['<|endoftext|>']
    )
    tokenizer.train_from_iterator(['network flow novelty known unknown {"summary": "x"}'], trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token='<|endoftext|>', pad_token='<|endoftext|>')
    config = GPT2Config(
        vocab_size=len(fast), n_positions=4096, n_embd=16, n_layer=1, n_head=2, eos_token_id=fast.eos_token_id
    )
    GPT2LMHeadModel(config).save_pretrained(path)
    fast.save_pretrained(path)


def test_cli_runs_llm_arms_and_resumes(tmp_path):
    csv = tmp_path / 'flows.csv'
    _make_csv(csv)
    root = tmp_path / 'models'
    _save_tiny_checkpoint(root / 'tiny')
    manifest = tmp_path / 'models.toml'
    manifest.write_text(
        '[models.tiny]\nhub_id = "local/tiny"\nrevision = "0123456789abcdef0123456789abcdef01234567"\nlicence = "mit"\ndtype = "float32"\n'
    )
    env = {
        **os.environ,
        'FIRCE_LLM_MODEL_ROOT': str(root),
        'FIRCE_LLM_MANIFEST': str(manifest),
        'HF_HUB_OFFLINE': '1',
    }
    cmd = [
        sys.executable, '-m', 'firce.experiments', '--preset', 'dfair', '--dataPath', str(csv),
        '--out', str(tmp_path / 'out'), '--studyC', '--studyBSamples', '2', '--modelVariant', 'knn',
        '--seeds', '0', '--noveltyLlmModels', 'tiny', '--noveltyPromptStrategies', 'zero_shot', 'cot',
        '--runId', 'fixed',
    ]  # fmt: skip

    def run():
        result = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120, check=False)
        assert result.returncode == 0, result.stderr[-3000:]
        return result.stdout.strip().splitlines()[-1]

    run_dir = run()
    assert run_dir.endswith(os.path.join('dfair', 'fixed'))
    seed_dir = tmp_path / 'out' / 'dfair' / 'fixed' / 'seed_0'
    arm_files = sorted(p.name for p in (seed_dir / 'study_c_llm').iterdir())
    assert arm_files == ['tiny__cot.jsonl', 'tiny__zero_shot.jsonl']
    config = json.loads((seed_dir.parent / 'config.json').read_text())
    assert [a['arm'] for a in config['llm_arms']] == ['tiny:zero_shot', 'tiny:cot']
    assert config['llm_arms'][0]['hub_id'] == 'local/tiny'
    summary = json.loads((seed_dir / 'study_c_summary.json').read_text())
    assert set(summary['llm']) == {'tiny:zero_shot', 'tiny:cot'}
    rows = [json.loads(line) for line in (seed_dir / 'study_c.jsonl').read_text().splitlines()]
    assert rows
    assert set(rows[0]['llm_reports']) == set(rows[0]['scores']['llm']) == {'tiny:zero_shot', 'tiny:cot'}
    stamps = {p.name: p.stat().st_mtime_ns for p in (seed_dir / 'study_c_llm').iterdir()}

    run()
    assert {p.name: p.stat().st_mtime_ns for p in (seed_dir / 'study_c_llm').iterdir()} == stamps


@pytest.mark.parametrize(
    ['flag', 'value'],
    [
        ('--noveltyLlmModels', ['tiny']),
        ('--noveltyPromptStrategies', ['cot']),
        ('--noveltyLlmBackendType', ['hf']),
        ('--noveltyLlmModelPath', ['/models/tiny']),
        ('--noveltyLlmBackendType', ['']),
        ('--noveltyLlmModelPath', ['']),
    ],
)
def test_llm_flag_without_study_c_exits_with_error(flag, value, monkeypatch, capsys):
    from firce.experiments import __main__ as cli

    def fail(*args, **kwargs):
        pytest.fail('run_experiment must not be reached')

    monkeypatch.setattr(cli, 'run_experiment', fail)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(['--preset', 'dfair', flag, *value])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert '--studyC' in err
    assert flag in err


def test_run_experiment_refuses_legacy_backend_with_manifest_models(tmp_path, monkeypatch):
    from firce.experiments.driver import ExperimentOptions, run_experiment
    from firce.experiments.presets import PRESETS

    def fail(*args, **kwargs):
        pytest.fail('create_local_llm_backend must not be reached')

    monkeypatch.setattr('firce.novelty.llm_reporting.create_local_llm_backend', fail)
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match=r'llm_backend_type.*llm_models|llm_models.*llm_backend_type'):
        options = ExperimentOptions(study_c=True, llm_backend_type='transformers', llm_models=['tiny'])
        run_experiment(PRESETS['dfair'], [0], out, options)
    assert not out.exists()


def test_cli_refuses_legacy_backend_with_manifest_models(monkeypatch, capsys):
    from firce.experiments import __main__ as cli

    def fail(*args, **kwargs):
        pytest.fail('run_experiment must not be reached')

    monkeypatch.setattr(cli, 'run_experiment', fail)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(['--preset', 'dfair', '--studyC', '--noveltyLlmBackendType', 'hf', '--noveltyLlmModels', 'tiny'])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert '--noveltyLlmBackendType' in err
    assert '--noveltyLlmModels' in err
