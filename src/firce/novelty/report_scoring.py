# firce.novelty.report_scoring
"""
Claim extraction and scoring for Study C reports (#211).

A report (template or LLM; both share keys summary/suggested_label/raw_output)
makes claims about one flagged flow: its nearest class, whether it is novel,
which device it came from and when the attack happened. extract_claims reads
those claims from the report text; score_claims checks them against the
flow's truth. Both are pure functions with no model or file access.

Protocol is not a claim field.
"""

import json
import re

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, TypedDict

from firce.classes import canonicalize_label

CORRECT = 'correct'
INCORRECT = 'incorrect'
UNSUPPORTED = 'unsupported'
NOT_CLAIMED = 'not_claimed'

_NEAREST_RE = re.compile(r'nearest(?:\s+(?:to|class))?\s*[:=]?\s*(?:class\s+)?', re.IGNORECASE)
_LABEL_RE = re.compile(r'suggested_label\s*:\s*(.*)', re.IGNORECASE)
_UNKNOWN_RE = re.compile(r'^\W*(?:unknown|novel)\b', re.IGNORECASE)
_UNIX_RE = re.compile(r'(?<![\d.])\d{9,10}(?:\.\d+)?(?![\d.]*\d)')
_TECHNIQUE_RE = re.compile(r'\bT\d{4}(?:\.\d{3})?\b')
_TECHNIQUE_MAP_PATH = Path(__file__).parent / 'data' / 'class_technique_map.json'
_ISO_RE = re.compile(r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?')


class Claims(TypedDict):
    """What a report asserts about one flagged flow; a field is None when the report omits it."""

    nearest_class: Optional[str]
    novelty_call: Optional[bool]  # True when the suggested label says unknown
    device: Optional[str]
    timing: Optional[tuple[float, ...]]  # claimed unix times


class FlowTruth(TypedDict):
    """Ground truth for one flagged flow."""

    true_label: str
    device: Optional[str]
    attempt_span: Optional[tuple[float, float]]  # (start_unix, end_unix) of the matched attack attempt
    gt_available: bool  # False when the dataset has no attack logs (timing is then not scored)


class ClaimScores(TypedDict):
    """Per-field status in {correct, incorrect, unsupported, not_claimed}; timing is None when not scored."""

    cls: str
    device: str
    timing: Optional[str]
    novelty_call_correct: Optional[bool]
    nearest_class_correct: Optional[bool]


def _longest_first(vocab: Iterable[str]) -> list[str]:
    return sorted({v for v in vocab if v}, key=lambda v: (-len(v), v))


def _match_at(text: str, pos: int, vocab: list[str]) -> Optional[str]:
    """Return the vocabulary entry that starts at text[pos] as a whole token, longest first."""
    for name in vocab:
        end = pos + len(name)
        if text[pos:end].lower() == name.lower() and not (end < len(text) and text[end].isalnum()):
            return name
    return None


def _find_class(text: str, class_vocab: list[str]) -> Optional[str]:
    # Anchor on 'nearest ...' so a class name inside a feature phrase is never taken.
    for anchor in _NEAREST_RE.finditer(text):
        found = _match_at(text, anchor.end(), class_vocab)
        if found:
            return found
    label = _LABEL_RE.search(text)
    if label:
        # LLM reports may give the class directly as the suggested label.
        return _match_at(label.group(1).strip(), 0, class_vocab)
    return None


def _find_device(text: str, device_vocab: list[str]) -> Optional[str]:
    best: Optional[tuple[int, str]] = None
    for name in device_vocab:
        pattern = rf'(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])'
        m = re.search(pattern, text, re.IGNORECASE)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    return best[1] if best else None


def _iso_to_unix(value: str) -> Optional[float]:
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _find_times(text: str) -> Optional[tuple[float, ...]]:
    times = [_iso_to_unix(m.group()) for m in _ISO_RE.finditer(text)]
    remainder = _ISO_RE.sub(' ', text)
    times += [float(m.group()) for m in _UNIX_RE.finditer(remainder)]
    found = tuple(t for t in times if t is not None)
    return found or None


def extract_claims(text: str, class_vocab: Iterable[str], device_vocab: Iterable[str]) -> Claims:
    """
    Read the claims a report makes about its flagged flow.

    Args:
        text: A report's raw_output (template or LLM).
        class_vocab: Every class name a report may name.
        device_vocab: Every device name a report may name.

    Returns:
        Claims; a field the report does not state is None. nearest_class is read
        only from 'nearest ...' phrasing (or a suggested_label that is a bare class),
        never from a class name inside a feature phrase.
    """
    classes = _longest_first(class_vocab)
    devices = _longest_first(device_vocab)
    label = _LABEL_RE.search(text)
    return Claims(
        nearest_class=_find_class(text, classes),
        novelty_call=bool(_UNKNOWN_RE.match(label.group(1))) if label else None,
        device=_find_device(text, devices),
        timing=_find_times(text),
    )


def _score_timing(claims: Claims, truth: FlowTruth) -> Optional[str]:
    if not truth['gt_available']:
        return None
    if claims['timing'] is None:
        return NOT_CLAIMED
    span = truth['attempt_span']
    if span is None:
        return UNSUPPORTED
    start, end = span
    return CORRECT if all(start <= t <= end for t in claims['timing']) else INCORRECT


def score_claims(claims: Claims, truth: FlowTruth, held_out: Iterable[str]) -> ClaimScores:
    """
    Score a report's claims against one flow's truth.

    Rules: class is correct iff nearest_class equals true_label (a benign or
    false-alarm flow therefore scores incorrect); device is compared with the
    flow's own device (unsupported when the flow has none); timing is correct
    iff every claimed time lies inside attempt_span, incorrect if any lies
    outside, unsupported when the flow has no attempt, and None (not scored)
    when gt_available is False; novelty_call_correct holds iff 'says unknown'
    equals 'true_label is held out'. An omitted field is not_claimed (None for
    the two naming booleans).
    """
    nearest = claims['nearest_class']
    class_correct = None if nearest is None else nearest == truth['true_label']
    novelty_correct = (
        None if claims['novelty_call'] is None else claims['novelty_call'] == (truth['true_label'] in set(held_out))
    )
    if claims['device'] is None:
        device = NOT_CLAIMED
    elif truth['device'] is None:
        device = UNSUPPORTED
    else:
        device = CORRECT if claims['device'] == truth['device'] else INCORRECT
    return ClaimScores(
        cls=NOT_CLAIMED if class_correct is None else (CORRECT if class_correct else INCORRECT),
        device=device,
        timing=_score_timing(claims, truth),
        novelty_call_correct=novelty_correct,
        nearest_class_correct=class_correct,
    )


CONSISTENCY_FIELDS = ('nearest_class', 'device', 'novelty_call')


@lru_cache(maxsize=1)
def load_class_technique_map() -> dict[str, tuple[str, ...]]:
    """Load {class: MITRE technique ids} from data/class_technique_map.json (classes the CAPEX design doc ties)."""
    raw = json.loads(_TECHNIQUE_MAP_PATH.read_text())['map']
    return {name: tuple(ids) for name, ids in raw.items()}


def _technique_matches(claimed: str, mapped: Iterable[str]) -> bool:
    return any(claimed == t or claimed.startswith(f'{t}.') or t.startswith(f'{claimed}.') for t in mapped)


def _nearest_line_techniques(text: str) -> list[str]:
    found: list[str] = []
    for anchor in _NEAREST_RE.finditer(text):
        line = text[anchor.end() :].split('\n', 1)[0]
        found += _TECHNIQUE_RE.findall(line)
    return found


def score_naming(
    report: Mapping[str, Any],
    true_label: str,
    class_vocab: Iterable[str],
    technique_map: Mapping[str, Sequence[str]] | None = None,
) -> Optional[bool]:
    """
    Score whether a report names its flow's true class.

    The names read are the report's suggested_label and its 'nearest ...' class. A name counts as correct when it is
    the true class or a technique id the map ties to the true class (a sub-technique matches its parent and vice
    versa). Returns True if any name is correct, False if the report names something but nothing correct, and None
    when it names no class or technique.
    """
    mapped = (load_class_technique_map() if technique_map is None else technique_map).get(true_label, ())
    vocab = _longest_first(class_vocab)
    raw = str(report.get('raw_output') or '')
    suggested = str(report.get('suggested_label') or '').strip()
    classes = [c for c in (_match_at(suggested, 0, vocab) if suggested else None, _find_class(raw, vocab)) if c]
    try:
        classes.append(canonicalize_label(suggested))
    except ValueError:
        pass
    techniques = _TECHNIQUE_RE.findall(suggested) + _nearest_line_techniques(raw)
    if not classes and not techniques:
        return None
    return true_label in classes or any(_technique_matches(t, mapped) for t in techniques)


def score_consistency(claims_by_strategy: Sequence[Claims]) -> Optional[float]:
    """
    Fraction of CONSISTENCY_FIELDS on which every claim set agrees (an omitted claim counts as a value).

    Returns None for fewer than two claim sets, since nothing is compared.
    """
    if len(claims_by_strategy) < 2:
        return None
    agree = sum(len({repr(c[field]) for c in claims_by_strategy}) == 1 for field in CONSISTENCY_FIELDS)
    return agree / len(CONSISTENCY_FIELDS)
