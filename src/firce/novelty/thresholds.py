# firce.novelty.thresholds
"""
Threshold selection for the novelty decision rules.

Picks tau and/or alpha on known-class validation data so that a rule's false-alert
rate (the share of known-class samples it flags as novel) matches a target. The
combined rule uses one shared validation quantile for tau and alpha, so its thresholds and
flagged set grow monotonically with the target. The caller supplies the validation split;
nothing here is random.
"""

import math

from typing import Any, Dict

import numpy as np

from firce.novelty.decision_rules import (
    NOVELTY_RULES,
    apply_novelty_rule,
    margin_confidence,
    max_softmax_confidence,
    normalized_entropy,
)

DEFAULT_FA_TARGETS = (0.01, 0.05, 0.10)
FA_MODES = ('pooled', 'class_balanced', 'per_class')


def _quantile_threshold(signal: np.ndarray, target_fa: float) -> float:
    """Largest threshold t such that the rate of signal < t is <= target_fa."""
    k = int(np.floor(target_fa * signal.shape[0] + 1e-9))
    return float(np.sort(signal)[k])


def _select_combined(confidence: np.ndarray, max_p: np.ndarray, target_fa: float) -> tuple[float, float]:
    """
    Shared-quantile thresholds for the combined rule.

    tau and alpha are the k-th order statistics of confidence and max_p for one shared rank k, so the
    false-alert rate (confidence < tau) & (max_p < alpha) is nondecreasing in k. Returns the pair for the
    largest k whose rate is at or below target_fa, found by binary search; k = 0 flags nothing, so a
    solution always exists. Ties resolve to the strict < comparison, which never over-flags.
    """
    n = confidence.shape[0]
    sorted_c = np.sort(confidence)
    sorted_p = np.sort(max_p)

    def rate(k: int) -> float:
        return float(np.mean((confidence < sorted_c[k]) & (max_p < sorted_p[k])))

    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if rate(mid) <= target_fa:
            lo = mid
        else:
            hi = mid - 1
    return float(sorted_c[lo]), float(sorted_p[lo])


def _with_achieved(
    rule: str, probas_val: np.ndarray, all_class_p_values_val: Dict[Any, np.ndarray], tau: float, alpha: float
) -> Dict[str, float]:
    flags = apply_novelty_rule(rule, probas_val, all_class_p_values_val, tau, alpha)
    return {'tau': tau, 'alpha': alpha, 'achieved_fa': float(np.mean(flags))}


def _rank_signals(
    rule: str, probas_val: np.ndarray, all_class_p_values_val: Dict[Any, np.ndarray]
) -> tuple[list[np.ndarray], Any]:
    """Return the sorted signals a rule ranks on and a function mapping a rank k to (tau, alpha)."""
    if rule == 'margin':
        sorted_s = np.sort(margin_confidence(probas_val))
        return [sorted_s], lambda k: (float(sorted_s[k]), 0.0)
    if rule == 'entropy':
        sorted_s = np.sort(-normalized_entropy(probas_val))
        return [sorted_s], lambda k: (-float(sorted_s[k]), 0.0)
    confidence = max_softmax_confidence(probas_val)
    max_p = np.max(np.stack(list(all_class_p_values_val.values()), axis=1), axis=1)
    if rule == 'confidence':
        sorted_s = np.sort(confidence)
        return [sorted_s], lambda k: (float(sorted_s[k]), 0.0)
    if rule == 'conformal':
        sorted_s = np.sort(max_p)
        return [sorted_s], lambda k: (1.0, float(sorted_s[k]))
    sorted_c, sorted_p = np.sort(confidence), np.sort(max_p)
    return [sorted_c, sorted_p], lambda k: (float(sorted_c[k]), float(sorted_p[k]))


def _select_class_matched(
    rule: str,
    probas_val: np.ndarray,
    all_class_p_values_val: Dict[Any, np.ndarray],
    target_fa: float,
    mode: str,
    y_val: np.ndarray,
) -> Dict[str, Any] | None:
    """
    Loosest shared threshold whose class-aware false-alert objective is at or below target_fa.

    Every class's flag rate is nondecreasing in the shared rank k, so the worst-class rate and the
    unweighted class mean are too, and the largest feasible k is found by binary search. Only classes
    with at least ceil(1/target_fa) rows constrain. Returns None when no class constrains.
    """
    min_rows = math.ceil(1.0 / target_fa - 1e-9)
    classes, counts = np.unique(y_val, return_counts=True)
    constrain = [c for c, n in zip(classes, counts) if n >= min_rows]
    excluded = sorted(str(c) for c, n in zip(classes, counts) if n < min_rows)
    if not constrain:
        return None
    masks = [y_val == c for c in constrain]
    signals, thresholds_at = _rank_signals(rule, probas_val, all_class_p_values_val)

    def objective(k: int) -> float:
        tau, alpha = thresholds_at(k)
        flags = apply_novelty_rule(rule, probas_val, all_class_p_values_val, tau, alpha)
        rates = [float(np.mean(flags[m])) for m in masks]
        return max(rates) if mode == 'per_class' else float(np.mean(rates))

    lo, hi = 0, signals[0].shape[0] - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if objective(mid) <= target_fa:
            lo = mid
        else:
            hi = mid - 1
    tau, alpha = thresholds_at(lo)
    return {**_with_achieved(rule, probas_val, all_class_p_values_val, tau, alpha), 'excluded_classes': excluded}


def select_thresholds(
    rule: str,
    probas_val: np.ndarray,
    all_class_p_values_val: Dict[Any, np.ndarray],
    target_fa: float,
    mode: str = 'pooled',
    y_val: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Select tau and alpha for a novelty rule on known-class validation data.

    Args:
        rule: One of NOVELTY_RULES.
        probas_val: Validation probability matrix of shape (n_samples, n_classes).
        all_class_p_values_val: Per-class validation p-values, as from compute_all_class_p_values.
        target_fa: Target false-alert rate in (0, 1).
        mode: One of FA_MODES. `pooled` matches the flag rate over all rows; `class_balanced` matches the
            unweighted mean of per-class flag rates; `per_class` matches the worst per-class flag rate.
            Class-aware modes pick one shared threshold and only classes with at least ceil(1/target_fa)
            rows constrain it.
        y_val: Class name of each validation row; required by the class-aware modes.

    Returns:
        {'tau', 'alpha', 'achieved_fa'}; the unused threshold of a single-signal rule is
        inert (alpha 0.0 for confidence, margin and entropy, tau 1.0 for conformal). achieved_fa is the pooled flag
        rate of apply_novelty_rule on the validation data. In `pooled` mode it never exceeds target_fa. Class-aware
        modes add `excluded_classes` (sorted names below the row floor) and, when no class constrains and the
        result falls back to pooled, `fallback: 'pooled'`.

    Raises:
        ValueError: On an unknown rule or mode, a target outside (0, 1), empty input, or a class-aware mode
            without y_val of matching length.
    """
    if rule not in NOVELTY_RULES:
        raise ValueError(f'Unknown novelty rule {rule!r}; expected one of {NOVELTY_RULES}')
    if mode not in FA_MODES:
        raise ValueError(f'Unknown false-alert mode {mode!r}; expected one of {FA_MODES}')
    if not 0.0 < target_fa < 1.0:
        raise ValueError(f'target_fa must be in (0, 1), got {target_fa}')
    if probas_val.shape[0] == 0 or not all_class_p_values_val:
        raise ValueError('Validation data is empty')
    if mode != 'pooled':
        if y_val is None:
            raise ValueError(f'mode {mode!r} requires y_val')
        y_val = np.asarray(y_val)
        if y_val.shape[0] != probas_val.shape[0]:
            raise ValueError(f'y_val has {y_val.shape[0]} entries for {probas_val.shape[0]} validation rows')
        matched = _select_class_matched(rule, probas_val, all_class_p_values_val, target_fa, mode, y_val)
        if matched is not None:
            return matched
        excluded = sorted(str(c) for c in np.unique(y_val))
        pooled = select_thresholds(rule, probas_val, all_class_p_values_val, target_fa)
        return {**pooled, 'excluded_classes': excluded, 'fallback': 'pooled'}

    if rule == 'margin':
        tau, alpha = _quantile_threshold(margin_confidence(probas_val), target_fa), 0.0
        return _with_achieved(rule, probas_val, all_class_p_values_val, tau, alpha)
    if rule == 'entropy':
        # Entropy flags high values; negating turns the upper tail into the lower tail _quantile_threshold takes.
        tau, alpha = -_quantile_threshold(-normalized_entropy(probas_val), target_fa), 0.0
        return _with_achieved(rule, probas_val, all_class_p_values_val, tau, alpha)
    confidence = max_softmax_confidence(probas_val)
    max_p = np.max(np.stack(list(all_class_p_values_val.values()), axis=1), axis=1)
    if rule == 'confidence':
        tau, alpha = _quantile_threshold(confidence, target_fa), 0.0
    elif rule == 'conformal':
        tau, alpha = 1.0, _quantile_threshold(max_p, target_fa)
    else:
        tau, alpha = _select_combined(confidence, max_p, target_fa)
    return _with_achieved(rule, probas_val, all_class_p_values_val, tau, alpha)
