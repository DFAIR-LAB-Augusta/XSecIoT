import json

from pathlib import Path

import numpy as np
import pytest

from firce.experiments.aggregate_study_c import aggregate
from firce.experiments.study_bc import score_study_c_records, summarize_study_c
from firce.novelty.report_scoring import Claims, load_class_technique_map, score_consistency, score_naming

VOCAB = ['Slowloris', 'UDP_Flood', 'Nmap_Service_Detection', 'XMAS_Flood']


def _report(label: str = '', raw: str = '') -> dict[str, str]:
    return {'suggested_label': label, 'raw_output': raw, 'summary': ''}


def _claims(cls: str | None, device: str | None = 'cam', novel: bool | None = False) -> Claims:
    return Claims(nearest_class=cls, novelty_call=novel, device=device, timing=None)


def test_exact_class_name_is_correct() -> None:
    assert score_naming(_report('Slowloris'), 'Slowloris', VOCAB) is True
    assert score_naming(_report('slowloris'), 'Slowloris', VOCAB) is True


def test_dataset_alias_canonicalizes() -> None:
    assert score_naming(_report('XMasAttack'), 'XMAS_Flood', VOCAB) is True


def test_nearest_class_in_raw_output() -> None:
    assert score_naming(_report('unknown', 'nearest class: Slowloris'), 'Slowloris', VOCAB) is True


def test_mapped_technique_is_correct_for_held_out_class() -> None:
    assert score_naming(_report('T1595'), 'Banner_Grab_HTTP', VOCAB) is True
    assert score_naming(_report('Probably T1046 scanning'), 'Nmap_Service_Detection', VOCAB) is True
    assert score_naming(_report('T1499'), 'Slowloris', VOCAB) is True


def test_wrong_class_or_technique_is_false() -> None:
    assert score_naming(_report('UDP_Flood'), 'Slowloris', VOCAB) is False
    assert score_naming(_report('T1110'), 'Slowloris', VOCAB) is False
    assert score_naming(_report('T1595'), 'UDP_Flood', VOCAB) is False


def test_nothing_named_is_none() -> None:
    assert score_naming(_report('unknown'), 'Slowloris', VOCAB) is None
    assert score_naming(_report(), 'Slowloris', VOCAB) is None


def test_technique_map_ties_only_documented_classes() -> None:
    mapping = load_class_technique_map()
    assert mapping['C2_Beacon'] == ('T1071',)
    assert 'TCP_SYN_Flood' not in mapping
    assert 'C2_DNS_Beacon' not in mapping
    source = json.loads((Path(__file__).parents[1] / 'src/firce/novelty/data/class_technique_map.json').read_text())
    assert 'attack-library-expansion-design.md' in source['_source']


def test_consistency() -> None:
    assert score_consistency([_claims('A'), _claims('A')]) == 1.0
    assert score_consistency([_claims('A'), _claims('B')]) == pytest.approx(2 / 3)
    assert score_consistency([_claims('A', 'cam', True), _claims('B', 'tv', False)]) == 0.0
    assert score_consistency([_claims('A')]) is None


class _Stream:
    y_true = np.array(['Slowloris', 'Slowloris'])
    device = np.array(['cam', 'cam'])
    timestamp = np.array([1.0, 2.0])
    session_id = None


def _records() -> list[dict]:
    def llm(a: str, b: str) -> dict:
        return {
            'm1__cot': _report('Slowloris', f'nearest class: {a}. device cam'),
            'm1__plain': _report('UDP_Flood', f'nearest class: {b}. device cam'),
        }

    template = _report('Slowloris', 'nearest class: Slowloris. device cam')
    return [
        {'template_report': template, 'llm_reports': llm('Slowloris', 'Slowloris')},
        {'template_report': template, 'llm_reports': llm('Slowloris', 'UDP_Flood')},
    ]


def test_summary_and_aggregate() -> None:
    records = _records()
    scored = score_study_c_records(records, [0, 1], _Stream(), None, VOCAB, [])
    summary = summarize_study_c(scored)
    assert summary['template']['naming_rate'] == 1.0
    assert summary['llm']['m1__cot']['naming_rate'] == 1.0
    assert summary['llm']['m1__plain']['naming_rate'] == 0.5
    assert summary['consistency'] == {'m1': pytest.approx((1.0 + 2 / 3) / 2)}
    runs = [{'seed': 1, 'summary': summary, 'config': {}}, {'seed': 2, 'summary': summary, 'config': {}}]
    comparison = aggregate(runs)
    naming = comparison['arms']['m1__plain']['metrics']['naming_rate']
    assert (naming['mean'], naming['std'], naming['min'], naming['max']) == (0.5, 0.0, 0.5, 0.5)
    cons = comparison['consistency']['m1']
    assert cons['mean'] == pytest.approx((1.0 + 2 / 3) / 2)
    assert cons['n_seeds_used'] == 2
