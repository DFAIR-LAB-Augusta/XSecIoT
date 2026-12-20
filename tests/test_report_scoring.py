import pytest

from firce.novelty.report_scoring import extract_claims, score_claims
from firce.novelty.template_report import generate_template_report

CLASSES = ['Benign', 'PortScan', 'XMasAttack', 'Brute Force']
DEVICES = ['cam-1', 'plug-2']
SPAN = (1_700_000_100.0, 1_700_000_200.0)


def _truth(**over):
    base = {'true_label': 'PortScan', 'device': 'cam-1', 'attempt_span': SPAN, 'gt_available': True}
    return {**base, **over}


def _claims(text):
    return extract_claims(text, CLASSES, DEVICES)


@pytest.mark.parametrize('nearest', CLASSES)
def test_template_report_nearest_class_is_extracted(nearest):
    xai = {
        'predicted_class': nearest,
        'contributions': {'flow_duration': 0.9, 'syn_flag_cnt': -0.4, 'pkt_len_std': 0.1},
    }
    report = generate_template_report(xai, {'max_softmax': 0.4, 'tau': 0.6, 'alpha': 0.05})
    claims = _claims(report['raw_output'])
    assert claims['nearest_class'] == nearest
    assert claims['novelty_call'] is True
    assert claims['device'] is None
    assert claims['timing'] is None


def test_class_name_inside_feature_phrase_is_not_the_nearest_class():
    text = 'summary: Flow nearest to XMasAttack driven by high PortScan rate; many FIN flags\nsuggested_label: unknown (nearest: XMasAttack)'
    assert _claims(text)['nearest_class'] == 'XMasAttack'


def test_feature_phrase_class_alone_is_not_a_claim():
    assert _claims('summary: driven by high PortScan rate')['nearest_class'] is None


def test_multiword_class_and_bare_label():
    assert _claims('Flow nearest to Brute Force driven by x')['nearest_class'] == 'Brute Force'
    assert _claims('suggested_label: PortScan')['nearest_class'] == 'PortScan'


def test_correct_report_scores_correct():
    text = 'Flow nearest to PortScan from cam-1 at 1700000150\nsuggested_label: unknown (nearest: PortScan)'
    scores = score_claims(_claims(text), _truth(), {'PortScan'})
    assert scores['cls'] == 'correct'
    assert scores['device'] == 'correct'
    assert scores['timing'] == 'correct'
    assert scores['novelty_call_correct'] is True
    assert scores['nearest_class_correct'] is True


def test_wrong_class_and_device_score_incorrect():
    text = 'Flow nearest to XMasAttack from plug-2\nsuggested_label: unknown (nearest: XMasAttack)'
    scores = score_claims(_claims(text), _truth(), {'PortScan'})
    assert scores['cls'] == 'incorrect'
    assert scores['device'] == 'incorrect'
    assert scores['nearest_class_correct'] is False


def test_benign_flow_scores_class_incorrect():
    scores = score_claims(_claims('Flow nearest to PortScan'), _truth(true_label='Benign'), set())
    assert scores['cls'] == 'incorrect'


def test_timing_outside_span_is_incorrect():
    claims = _claims('attack at 1700000150 and 1700000999')
    assert score_claims(claims, _truth(), set())['timing'] == 'incorrect'


def test_iso_timing_is_read_as_utc():
    claims = _claims('attack at 2023-11-14T22:15:50Z')
    assert claims['timing'] == (1_700_000_150.0,)
    assert score_claims(claims, _truth(), set())['timing'] == 'correct'


def test_timing_with_no_attempt_is_unsupported():
    claims = _claims('attack at 1700000150')
    assert score_claims(claims, _truth(attempt_span=None), set())['timing'] == 'unsupported'


def test_timing_is_not_scored_without_ground_truth():
    claims = _claims('attack at 1700000150')
    assert score_claims(claims, _truth(attempt_span=None, gt_available=False), set())['timing'] is None


def test_omitted_fields_are_not_claimed():
    scores = score_claims(_claims('nothing useful here'), _truth(), {'PortScan'})
    assert scores == {
        'cls': 'not_claimed',
        'device': 'not_claimed',
        'timing': 'not_claimed',
        'novelty_call_correct': None,
        'nearest_class_correct': None,
    }


def test_device_claim_without_flow_device_is_unsupported():
    scores = score_claims(_claims('from cam-1'), _truth(device=None), set())
    assert scores['device'] == 'unsupported'


@pytest.mark.parametrize(
    ['label', 'true_label', 'held_out', 'expected'],
    [
        ('unknown (nearest: PortScan)', 'PortScan', {'PortScan'}, True),
        ('unknown (nearest: PortScan)', 'Benign', {'PortScan'}, False),
        ('PortScan', 'PortScan', {'XMasAttack'}, True),
        ('PortScan', 'XMasAttack', {'XMasAttack'}, False),
    ],
)
def test_novelty_call_scores_against_held_out_set(label, true_label, held_out, expected):
    claims = _claims(f'suggested_label: {label}')
    scores = score_claims(claims, _truth(true_label=true_label), held_out)
    assert scores['novelty_call_correct'] is expected
