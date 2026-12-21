"""Tests for src/firce/novelty/llm_claims.py (#219)."""

import json

import pytest

from firce.novelty import llm_claims
from firce.novelty.llm_claims import build_claim_prompt, generate_claim_report
from firce.novelty.report_scoring import extract_claims

STRATEGIES = ['zero_shot', 'few_shot', 'cot']
KNOWN = ['Benign', 'PortScan', 'Mirai-Botnet']
DEVICES = ['cam-01', 'plug-02']

XAI = {
    'predicted_class': 'PortScan',
    'contributions': {'flow_duration': 1.5, 'tot_fwd_pkt': -0.7},
    'device': 'cam-01',
    'timestamp': '2023-05-04T10:11:12Z',
    'src_ip': '192.168.77.33',
    'payload': 'SECRETPAYLOADBYTES',
}
CTX = {
    'max_softmax': 0.42,
    'tau': 0.6,
    'alpha': 0.3,
    'device': 'plug-02',
    'timestamp': 1683195072,
    'src_ip': '10.9.8.7',
    'payload': 'OTHERPAYLOADBYTES',
}


class StubBackend:
    def __init__(self, text='not json at all'):
        self.text = text
        self.prompts = []

    def generate(self, prompt, max_new_tokens=128):
        self.prompts.append(prompt)
        return self.text


def _payload(strategy, nearest, call):
    data = {'summary': 'Odd flow.', 'suggested_label': 'odd flow', 'nearest_class': nearest, 'novelty_call': call}
    if strategy == 'cot':
        data['reasoning'] = 'Duration is high.'
    return json.dumps(data)


def _patch_outlines(monkeypatch, output=None, error=None):
    def fake(backend, prompt, schema, max_new_tokens):
        if error:
            raise error
        return output

    monkeypatch.setattr(llm_claims, '_generate_constrained', fake)


@pytest.mark.parametrize('strategy', STRATEGIES)
@pytest.mark.parametrize(
    ['nearest', 'call', 'expected'],
    [('PortScan', 'unknown', True), ('Mirai-Botnet', 'known', False)],
)
def test_round_trip_through_extract_claims(monkeypatch, strategy, nearest, call, expected):
    _patch_outlines(monkeypatch, output=_payload(strategy, nearest, call))
    result = generate_claim_report(StubBackend(), XAI, CTX, KNOWN, strategy)
    assert result['path'] == 'outlines'
    assert result['parsed'] is True
    assert (result['reasoning'] is not None) == (strategy == 'cot')
    claims = extract_claims(result['raw_output'], KNOWN, DEVICES)
    assert claims['nearest_class'] == nearest
    assert claims['novelty_call'] is expected


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_prompt_never_carries_device_time_ip_or_payload(strategy):
    prompt = build_claim_prompt(XAI, CTX, KNOWN, strategy)
    for leaked in ['cam-01', 'plug-02', '2023-05-04', '1683195072', '192.168.77.33', '10.9.8.7', 'PAYLOADBYTES']:
        assert leaked not in prompt
    for key in ['device', 'timestamp', 'src_ip', 'payload']:
        assert key not in prompt
    assert 'Mirai-Botnet' in prompt
    assert 'flow_duration' in prompt


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_few_shot_examples_are_json_shaped(strategy):
    prompt = build_claim_prompt(XAI, CTX, KNOWN, strategy)
    assert ('Example:' in prompt) == (strategy == 'few_shot')
    if strategy == 'few_shot':
        assert prompt.count('"novelty_call"') == 2


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        build_claim_prompt(XAI, CTX, KNOWN, 'bogus')
    with pytest.raises(ValueError):
        build_claim_prompt(XAI, CTX, [], 'zero_shot')
    with pytest.raises(ValueError):
        generate_claim_report(StubBackend(), XAI, CTX, [], 'zero_shot')


def test_fallback_path_extracts_first_json_object(monkeypatch):
    _patch_outlines(monkeypatch, error=RuntimeError('outlines broke'))
    backend = StubBackend('Sure! ' + _payload('zero_shot', 'PortScan', 'unknown') + ' trailing {"x": 1}')
    result = generate_claim_report(backend, XAI, CTX, KNOWN, 'zero_shot')
    assert result['path'] == 'fallback'
    assert result['parsed'] is True
    assert result['novelty_call'] == 'unknown'
    assert backend.prompts == [build_claim_prompt(XAI, CTX, KNOWN, 'zero_shot')]


@pytest.mark.parametrize('text', ['not json at all', _payload('zero_shot', 'NotAClass', 'known')])
def test_unparsed_path_keeps_raw_text(monkeypatch, text):
    _patch_outlines(monkeypatch, error=RuntimeError('outlines broke'))
    result = generate_claim_report(StubBackend(text), XAI, CTX, KNOWN, 'zero_shot')
    assert result['path'] == 'unparsed'
    assert result['parsed'] is False
    assert result['raw_output'] == text
    assert result['nearest_class'] is None


def test_schema_violation_from_outlines_falls_back(monkeypatch):
    _patch_outlines(monkeypatch, output='{"summary": "x"}')
    backend = StubBackend(_payload('zero_shot', 'Benign', 'known'))
    result = generate_claim_report(backend, XAI, CTX, KNOWN, 'zero_shot')
    assert result['path'] == 'fallback'
    assert result['parsed'] is True


def test_few_shot_examples_match_their_answers():
    prompt = build_claim_prompt(XAI, CTX, ['Benign', 'PortScan'], 'few_shot')
    blocks = prompt.split('Example:\n')[1:]
    assert len(blocks) == 2
    for block in blocks:
        predicted = block.split("Model's top predicted class:")[1].splitlines()[0].strip()
        answer = json.loads(next(line for line in block.splitlines() if line.startswith('{')))
        assert predicted == answer['nearest_class']
