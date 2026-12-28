"""Tests for Study C per-report resource cost (#227 T2): offline, CPU only, stub backend and tokenizer."""

import json

from types import SimpleNamespace

import pytest
import torch

from firce.experiments.aggregate_study_c import aggregate, load_seed_runs, render_comparison_md
from firce.experiments.study_bc import run_llm_arms, run_study_c, score_study_c_records, summarize_study_c

KNOWN = ['Benign', 'PortScan']
ANSWER = json.dumps({'summary': 'Odd.', 'suggested_label': 'odd', 'nearest_class': 'Benign', 'novelty_call': 'known'})
COST_KEYS = {'time_s', 'prompt_tokens', 'generated_tokens', 'gpu_peak_bytes'}


class StubTokenizer:
    chat_template = None

    def encode(self, text, add_special_tokens=True):
        return text.split()


class StubBackend:
    """Fallback-path backend (no model, so outlines fails) with a whitespace tokenizer."""

    model = None

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer

    def generate(self, prompt, max_new_tokens=128):
        return ANSWER


def _inputs(n=3):
    explanations = [
        {'predicted_class': 'Benign', 'contributions': {'flow_duration': 1.0}, 'top_features': []} for _ in range(n)
    ]
    contexts = [{'max_softmax': 0.4, 'tau': 0.6, 'alpha': 0.3} for _ in range(n)]
    return explanations, contexts


def _arm(strategy='zero_shot'):
    return {'arm': f'm1:{strategy}', 'model': 'm1', 'strategy': strategy}


def test_template_arm_records_time_and_no_tokens():
    explanations, contexts = _inputs()
    records = run_study_c(explanations, contexts)
    for record in records:
        cost = record['template_report']['cost']
        assert set(cost) == COST_KEYS
        assert cost['time_s'] >= 0
        assert cost['prompt_tokens'] is None
        assert cost['generated_tokens'] is None
        assert cost['gpu_peak_bytes'] is None


def test_llm_arm_records_tokens_and_time_and_no_gpu_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    explanations, contexts = _inputs()
    reports = run_llm_arms(
        explanations, contexts, KNOWN, [_arm()], tmp_path, lambda name: StubBackend(StubTokenizer())
    )['m1:zero_shot']
    for report in reports:
        cost = report['cost']
        assert set(cost) == COST_KEYS
        assert cost['time_s'] >= 0
        assert cost['prompt_tokens'] > 0
        assert cost['generated_tokens'] == len(ANSWER.split())
        assert cost['gpu_peak_bytes'] is None
    stored = [
        json.loads(line)['report']
        for line in (tmp_path / 'study_c_llm' / 'm1__zero_shot.jsonl').read_text().splitlines()
    ]
    assert stored == reports


def test_backend_without_tokenizer_leaves_token_counts_none(tmp_path):
    explanations, contexts = _inputs(1)
    report = run_llm_arms(explanations, contexts, KNOWN, [_arm()], tmp_path, lambda name: StubBackend())[
        'm1:zero_shot'
    ][0]
    assert report['cost']['prompt_tokens'] is None
    assert report['cost']['generated_tokens'] is None


def _scored(explanations, contexts, llm_reports):
    records = run_study_c(explanations, contexts)
    for i, record in enumerate(records):
        record['llm_reports'] = {arm: reports[i] for arm, reports in llm_reports.items()}
    stream = SimpleNamespace(
        y_true=['Benign'] * len(records), device=['d0'] * len(records), timestamp=[0.0] * len(records), session_id=None
    )
    return records, score_study_c_records(records, range(len(records)), stream, None, KNOWN, [])


def test_summary_has_mean_std_min_max_per_arm(tmp_path):
    explanations, contexts = _inputs()
    reports = run_llm_arms(explanations, contexts, KNOWN, [_arm()], tmp_path, lambda name: StubBackend(StubTokenizer()))
    for report, seconds in zip(reports['m1:zero_shot'], (1.0, 2.0, 3.0), strict=True):
        report['cost']['time_s'] = seconds
    records, scored = _scored(explanations, contexts, reports)
    summary = summarize_study_c(scored, records)
    time_stats = summary['llm']['m1:zero_shot']['cost']['time_s']
    assert time_stats == {'n': 3, 'mean': 2.0, 'std': 1.0, 'min': 1.0, 'max': 3.0}
    assert summary['llm']['m1:zero_shot']['cost']['gpu_peak_bytes']['n'] == 0
    assert summary['llm']['m1:zero_shot']['cost']['gpu_peak_bytes']['mean'] is None
    assert summary['template']['cost']['time_s']['n'] == 3
    assert summary['template']['cost']['prompt_tokens']['max'] is None


def test_rows_without_cost_fields_stay_readable(tmp_path):
    explanations, contexts = _inputs(2)
    reports = run_llm_arms(explanations, contexts, KNOWN, [_arm()], tmp_path, lambda name: StubBackend(StubTokenizer()))
    for report in reports['m1:zero_shot']:
        del report['cost']
    records, scored = _scored(explanations, contexts, reports)
    summary = summarize_study_c(scored, records)
    assert summary['llm']['m1:zero_shot']['cost']['time_s']['n'] == 0
    assert summary['llm']['m1:zero_shot']['n_rows'] == 2


def _cost(mean, low, high):
    return {'n': 3, 'mean': mean, 'std': 0.1, 'min': low, 'max': high}


def _write_seed(root, seed, time_mean):
    seed_dir = root / f'seed_{seed}'
    seed_dir.mkdir(parents=True)
    counts = {'correct': 1, 'incorrect': 0, 'unsupported': 0, 'not_claimed': 0}
    cost = {
        'time_s': _cost(time_mean, 0.0, 9.0),
        'prompt_tokens': _cost(None, None, None),
        'generated_tokens': _cost(None, None, None),
        'gpu_peak_bytes': _cost(None, None, None),
    }
    stats = {'n_rows': 1, 'cls': counts, 'device': counts, 'timing': None, 'cost': cost}
    (seed_dir / 'study_c_summary.json').write_text(json.dumps({'template': stats, 'llm': None}))


def test_aggregate_cost_across_seeds(tmp_path):
    _write_seed(tmp_path, 1, 1.0)
    _write_seed(tmp_path, 2, 3.0)
    comparison = aggregate(load_seed_runs([tmp_path]))
    time_stats = comparison['arms']['template']['cost']['time_s']
    assert time_stats['per_seed'] == {'1': 1.0, '2': 3.0}
    assert time_stats['mean'] == 2.0
    assert time_stats['min'] == 1.0
    assert time_stats['max'] == 3.0
    assert time_stats['std'] == pytest.approx(2**0.5)
    assert comparison['arms']['template']['cost']['gpu_peak_bytes']['mean'] is None
    assert '## Cost per report' in render_comparison_md(comparison)
