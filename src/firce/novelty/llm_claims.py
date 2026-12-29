# firce.novelty.llm_claims
"""
Claim-report generation for Study C (#219).

The prompt gives the model only the flow-level feature contributions and the
novelty-signal scalars, plus the list of known classes, and asks for a nearest
known class and a known/unknown call. Output is grammar-constrained JSON via
outlines; the result is rendered to text that report_scoring.extract_claims reads.

Governance note: only the fields llm_reporting formats (predicted class, feature
contributions, max_softmax/tau/alpha) ever reach the prompt - never device, time,
IP or payload data.
"""

import json
import logging
import sys
import time

from typing import Any, Literal, Optional

import outlines

from pydantic import BaseModel, Field, ValidationError, create_model

from firce.novelty.llm_reporting import _VALID_STRATEGIES, LocalLLMBackend, _format_context_block

logger = logging.getLogger(__name__)

_TOP_K = 5
_EXAMPLE_CONTRIBUTIONS = (
    {'flow_duration': 1.2, 'tot_fwd_pkt': -0.1},
    {'tot_fwd_pkt': 2.1, 'flow_duration': -0.9},
)
_EXAMPLE_NOVELTY = (
    {'max_softmax': 0.91, 'tau': 0.6, 'alpha': 0.3},
    {'max_softmax': 0.41, 'tau': 0.6, 'alpha': 0.3},
)


def _build_schema(known_classes: list[str], strategy: str) -> type[BaseModel]:
    fields: dict[str, Any] = {
        'summary': (str, Field(max_length=200)),
        'suggested_label': (str, Field(max_length=80)),
        'nearest_class': (Literal[tuple(known_classes)], ...),
        'novelty_call': (Literal['known', 'unknown'], ...),
    }
    if strategy == 'cot':
        fields = {'reasoning': (str, Field(max_length=400)), **fields}
    return create_model('ClaimReportSchema', **fields)


def _check_args(known_classes: list[str], strategy: str) -> None:
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(f'Unknown prompt strategy {strategy!r}; expected one of {_VALID_STRATEGIES}')
    if not known_classes:
        raise ValueError('known_classes must not be empty')


def _example_json(strategy: str, nearest: str, call: str, summary: str, label: str) -> str:
    example: dict[str, str] = {}
    if strategy == 'cot':
        example['reasoning'] = 'The strongest contributions point at ' + (
            'the predicted class.' if call == 'known' else 'no known class.'
        )
    example.update(summary=summary, suggested_label=label, nearest_class=nearest, novelty_call=call)
    return json.dumps(example)


def build_claim_prompt(
    xai_result: dict, novelty_context: dict, known_classes: list[str], strategy: str = 'zero_shot'
) -> str:
    """
    Build a features-only prompt asking for a JSON claim report.

    Args:
        xai_result: Output of firce.novelty.explain ({'predicted_class', 'contributions'}).
        novelty_context: Novelty-signal scalars ({'max_softmax', 'tau', 'alpha'}).
        known_classes: Class names the model may name as the nearest known class.
        strategy: One of 'zero_shot', 'few_shot', 'cot'.

    Raises:
        ValueError: On an unknown strategy or an empty known_classes.
    """
    _check_args(known_classes, strategy)
    intro = (
        'You are a network security assistant. An event was flagged as a possible '
        'unknown/emerging behavior by an automated novelty-detection system.\n\n'
    )
    classes_block = 'Known classes: ' + ', '.join(known_classes) + '\n\n'
    fields = 'summary (one sentence), suggested_label (a short phrase), nearest_class (one known class), '
    fields += 'novelty_call ("known" if the flow belongs to a known class, otherwise "unknown")'
    if strategy == 'cot':
        fields = 'reasoning (brief step-by-step analysis, written first), ' + fields
    instruction = f'Respond with one JSON object with the keys {fields}.\n'

    examples_block = ''
    if strategy == 'few_shot':
        known, other = known_classes[0], known_classes[-1]
        answers = (
            _example_json(
                strategy, known, 'known', 'A flow with long duration and typical packet counts.', 'ordinary long flow'
            ),
            _example_json(
                strategy, other, 'unknown', 'A burst of short flows with high forward-packet counts.', 'scanning burst'
            ),
        )
        examples_block = 'Here are two worked examples of the expected response:\n\n'
        for predicted, contributions, example_context, answer in zip(
            (known, other), _EXAMPLE_CONTRIBUTIONS, _EXAMPLE_NOVELTY, answers, strict=True
        ):
            example_xai = {'predicted_class': predicted, 'contributions': contributions}
            examples_block += (
                'Example:\n' + _format_context_block(example_xai, example_context, _TOP_K) + answer + '\n\n'
            )
        examples_block += 'Now analyze this new event:\n\n'

    return (
        intro
        + examples_block
        + _format_context_block(xai_result, novelty_context, _TOP_K)
        + classes_block
        + instruction
    )


def render_claim_report(parsed: dict) -> str:
    """Render a validated report to text that report_scoring.extract_claims reads."""
    nearest = parsed['nearest_class']
    unknown = parsed['novelty_call'] == 'unknown'
    lead = 'Unknown' if unknown else nearest
    lines = [
        f'Nearest class: {nearest}',
        f'Novelty call: {parsed["novelty_call"]}',
        f'suggested_label: {lead} ({parsed["suggested_label"]})',
        f'Summary: {parsed["summary"]}',
    ]
    if parsed.get('reasoning') is not None:
        lines.append(f'Reasoning: {parsed["reasoning"]}')
    return '\n'.join(lines) + '\n'


def _generate_constrained(backend: Any, prompt: str, schema: type[BaseModel], max_new_tokens: int) -> str:
    tokenizer = backend.tokenizer
    if getattr(tokenizer, 'chat_template', None):
        prompt = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], add_generation_prompt=True, tokenize=False
        )
    outlines_model = outlines.from_transformers(backend.model, tokenizer)
    generator = outlines.Generator(outlines_model, schema)
    return generator(prompt, max_new_tokens=max_new_tokens)


def _first_json_object(text: str) -> Optional[str]:
    decoder = json.JSONDecoder()
    start = text.find('{')
    while start != -1:
        try:
            obj, end = decoder.raw_decode(text, start)
        except ValueError:
            start = text.find('{', start + 1)
            continue
        if isinstance(obj, dict):
            return text[start:end]
        start = text.find('{', start + 1)
    return None


def _generate_claim_report(
    backend: LocalLLMBackend,
    xai_result: dict,
    novelty_context: dict,
    known_classes: list[str],
    strategy: str = 'zero_shot',
    max_new_tokens: int = 256,
) -> dict:
    """
    Generate one claim report with the given prompt strategy.

    Tries grammar-constrained generation through outlines. When outlines raises,
    falls back to backend.generate on the same prompt, takes the first JSON object
    and validates it against the same schema. When that also fails, keeps the raw
    text and marks the result unparsed.

    Returns:
        Dict with raw_output (rendered text, or the raw generation when unparsed),
        summary, suggested_label, nearest_class, novelty_call ('known'/'unknown'),
        reasoning (None unless cot), strategy, parsed (bool), path
        ('outlines', 'fallback' or 'unparsed') and generated (the raw generation).
    """
    prompt = build_claim_prompt(xai_result, novelty_context, known_classes, strategy)
    schema = _build_schema(known_classes, strategy)
    result: dict[str, Any] = {
        'raw_output': '',
        'summary': None,
        'suggested_label': None,
        'nearest_class': None,
        'novelty_call': None,
        'reasoning': None,
        'strategy': strategy,
        'parsed': False,
        'path': 'unparsed',
        'generated': '',
    }

    generated: Optional[str] = None
    path = 'outlines'
    try:
        generated = _generate_constrained(backend, prompt, schema, max_new_tokens)
        report = schema.model_validate_json(generated)
    except Exception as exc:
        logger.warning('Constrained generation failed (%s); falling back to plain generation', exc)
        path = 'fallback'
        generated = backend.generate(prompt, max_new_tokens=max_new_tokens)
        report = None
        candidate = _first_json_object(generated)
        if candidate is not None:
            try:
                report = schema.model_validate_json(candidate)
            except ValidationError:
                report = None

    result['generated'] = generated
    if report is None:
        result['raw_output'] = generated
        return result

    parsed = report.model_dump()
    result.update({
        key: parsed.get(key) for key in ('summary', 'suggested_label', 'nearest_class', 'novelty_call', 'reasoning')
    })
    result.update(raw_output=render_claim_report(parsed), parsed=True, path=path)
    return result


def _gpu_peak_bytes() -> Optional[int]:
    """Peak CUDA memory allocated since the last reset, or None when torch is not loaded or CUDA is absent."""
    torch = sys.modules.get('torch')
    if torch is None or not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated())


def _token_count(tokenizer: Any, text: str) -> Optional[int]:
    encode = getattr(tokenizer, 'encode', None)
    if encode is None:
        return None
    return len(encode(text, add_special_tokens=False))


def generate_claim_report(
    backend: LocalLLMBackend,
    xai_result: dict,
    novelty_context: dict,
    known_classes: list[str],
    strategy: str = 'zero_shot',
    max_new_tokens: int = 256,
) -> dict:
    """
    Generate one claim report (see `_generate_claim_report`) and record its resource cost under `cost`.

    `cost` holds time_s (wall time), prompt_tokens and generated_tokens (None when the backend has no tokenizer;
    the prompt is counted without the chat template) and gpu_peak_bytes (None when torch is not loaded or CUDA is
    absent).
    """
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = _generate_claim_report(backend, xai_result, novelty_context, known_classes, strategy, max_new_tokens)
    elapsed = time.perf_counter() - start
    tokenizer = getattr(backend, 'tokenizer', None)
    prompt = build_claim_prompt(xai_result, novelty_context, known_classes, strategy)
    result['cost'] = {
        'time_s': elapsed,
        'prompt_tokens': _token_count(tokenizer, prompt),
        'generated_tokens': _token_count(tokenizer, result['generated']),
        'gpu_peak_bytes': _gpu_peak_bytes(),
    }
    return result
