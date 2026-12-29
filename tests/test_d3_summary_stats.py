"""Cross-seed summaries report mean, SD, min and max (deck slide 20)."""

import numpy as np
import pandas as pd
import pytest

from firce.experiments.aggregate_study_c import aggregate
from firce.experiments.study_a import summarize
from firce.experiments.study_bc import summarize_across_seeds


def _row(f1: float) -> dict:
    return {'rule': 'combined', 'target_fa': 0.05, 'fa_mode': 'per_class', 'macro_f1': f1}


def test_study_a_summary_has_min_and_max_next_to_mean_and_std():
    table = summarize({1: [_row(0.2)], 2: [_row(0.4)], 3: [_row(0.9)]})
    columns = list(table.columns)
    start = columns.index('macro_f1_mean')
    assert columns[start : start + 4] == ['macro_f1_mean', 'macro_f1_std', 'macro_f1_min', 'macro_f1_max']
    row = table.iloc[0]
    assert row['macro_f1_min'] == pytest.approx(0.2)
    assert row['macro_f1_max'] == pytest.approx(0.9)
    assert row['macro_f1_std'] == pytest.approx(np.std([0.2, 0.4, 0.9], ddof=1))
    assert isinstance(table, pd.DataFrame)


def _c_run(seed: int, correct: int) -> dict:
    stats = {'n_rows': 10, 'n_parsed': 10, 'cls': {'correct': correct}, 'novelty_call_accuracy': correct / 10}
    return {'seed': seed, 'summary': {'template': stats, 'llm': {}}, 'config': {}}


def test_study_c_aggregate_reports_mean_std_min_max():
    comparison = aggregate([_c_run(1, 2), _c_run(2, 4), _c_run(3, 9)])
    metric = comparison['arms']['template']['metrics']['cls_correct_rate']
    assert metric['mean'] == pytest.approx(0.5)
    assert metric['std'] == pytest.approx(np.std([0.2, 0.4, 0.9], ddof=1))
    assert (metric['min'], metric['max']) == (pytest.approx(0.2), pytest.approx(0.9))


def test_study_c_aggregate_std_is_none_with_one_seed():
    metric = aggregate([_c_run(1, 2)])['arms']['template']['metrics']['cls_correct_rate']
    assert metric['std'] is None
    assert metric['min'] == metric['max'] == pytest.approx(0.2)


def test_study_b_cross_seed_summary_reports_mean_std_min_max():
    def seed(latency: float, by_class: dict) -> dict:
        return {'shap': {'unknown': {'latency_mean': latency, 'n_explained': 5, 'by_class': by_class, 'none': None}}}

    summary = summarize_across_seeds([seed(1.0, {'a': 1}), seed(2.0, {}), seed(6.0, {})])
    metric = summary['shap']['unknown']['latency_mean']
    assert metric['mean'] == pytest.approx(3.0)
    assert metric['std'] == pytest.approx(np.std([1.0, 2.0, 6.0], ddof=1))
    assert (metric['min'], metric['max'], metric['n']) == (1.0, 6.0, 3)
    assert set(summary['shap']['unknown']) == {'latency_mean', 'n_explained'}
