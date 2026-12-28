"""
Study A evaluation: scored splits to per-seed metrics and a cross-seed summary (issue #181).

For each seed, rule and matched false-alert target, thresholds are chosen on the
validation split and applied to the stream. Open-world, closed-world and session
delay metrics are then computed and written under a per-run results directory.

Timestamps on DFAIR have minute resolution (risk R3, accepted), so delays are
multiples of 60 seconds and flows sharing a minute are tied in time order.
"""

from __future__ import annotations

import json
import subprocess

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, precision_score, recall_score

from firce.experiments.scoring import ScoredSplit
from firce.novelty.decision_rules import NOVELTY_RULES, apply_novelty_rule, margin_confidence, normalized_entropy
from firce.novelty.evaluation import evaluate_closed_world, evaluate_detection_delay, evaluate_open_world_novelty
from firce.novelty.thresholds import DEFAULT_FA_TARGETS, FA_MODES, select_thresholds

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path


DEFAULT_LOOKBACK_S = 1800
_KEY_COLUMNS = ('rule', 'target_fa', 'fa_mode')


def _max_p(split: ScoredSplit) -> np.ndarray:
    return np.max(np.stack(list(split.p_values.values()), axis=1), axis=1)


def novelty_scores(rule: str, split: ScoredSplit) -> np.ndarray:
    """
    Continuous novelty score (higher = more novel) for AUROC/AUPRC.

    1 - max_softmax for `confidence`, 1 - max p-value for `conformal` and
    1 - max(max_softmax, max p-value) for `combined`, 1 - margin for `margin` and
    normalised entropy for `entropy`.
    """
    max_softmax = np.max(split.probas, axis=1)
    if rule == 'confidence':
        return 1.0 - max_softmax
    if rule == 'conformal':
        return 1.0 - _max_p(split)
    if rule == 'combined':
        return 1.0 - np.maximum(max_softmax, _max_p(split))
    if rule == 'margin':
        return 1.0 - margin_confidence(split.probas)
    if rule == 'entropy':
        return normalized_entropy(split.probas)
    raise ValueError(f'Unknown novelty rule {rule!r}; expected one of {NOVELTY_RULES}')


def _stable_sessions(
    rows: np.ndarray,
    times: np.ndarray,
    held: np.ndarray,
    device: Any,
    lookback_s: float,
    blocked: Sequence[tuple[float, float]] = (),
) -> list[dict[str, Any]]:
    """Non-overlapping lookback_s windows with no held-out flow and no overlap with a `blocked` (start, end) span."""
    sessions: list[dict[str, Any]] = []
    window_start = float(times[0])
    while window_start <= times[-1]:
        window_end = window_start + lookback_s
        in_window = (times >= window_start) & (times < window_end)
        clear = not any(start < window_end and end >= window_start for start, end in blocked)
        if clear and in_window.any() and not held[in_window].any():
            sessions.append({
                'session_type': 'stable',
                'device': device,
                'index': rows[in_window],
                'change_point': None,
            })
        window_start += lookback_s
    return sessions


def _benign_spans(change_points: pd.DataFrame | None, device: Any) -> list[tuple[float, float]]:
    """(unix, unix) spans of the benign change points that apply to `device`."""
    if change_points is None:
        return []
    applies = change_points['device'].isna() | (change_points['device'] == device)
    return [(float(unix), float(unix)) for unix in change_points.loc[applies, 'unix']]


def _device_rows(stream: ScoredSplit, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row positions of `stream` where `mask` holds, time-sorted (stable), and their timestamps."""
    rows = np.flatnonzero(mask)
    rows = rows[np.argsort(stream.timestamp[rows], kind='stable')]
    return rows, stream.timestamp[rows]


def _benign_sessions(
    stream: ScoredSplit, held_out: Collection[str], lookback_s: float, change_points: pd.DataFrame
) -> list[dict[str, Any]]:
    """Benign sessions; held-out flows inside a window are dropped (no new attacks) and counted in `n_excluded_held_out`."""
    sessions: list[dict[str, Any]] = []
    for point in change_points.itertuples(index=False):
        mask = np.ones(len(stream.timestamp), dtype=bool)
        if stream.session_id is not None:
            mask &= stream.session_id == point.tag
        if isinstance(point.device, str):
            mask &= stream.device == point.device
        rows, times = _device_rows(stream, mask)
        in_window = (times >= point.unix - lookback_s) & (times <= point.unix + lookback_s)
        window = rows[in_window]
        is_held_out = np.isin(stream.y_true[window], list(held_out))
        sessions.append({
            'session_type': 'benign',
            'device': point.device if isinstance(point.device, str) else None,
            'index': window[~is_held_out],
            'change_point': float(point.unix),
            'tag': point.tag,
            'n_excluded_held_out': int(is_held_out.sum()),
        })
    return sessions


def build_sessions(
    stream: ScoredSplit,
    held_out: Collection[str],
    lookback_s: float = DEFAULT_LOOKBACK_S,
    gt_windows: pd.DataFrame | None = None,
    change_points: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """
    Build attack, benign and stable sessions from a stream (decision D5).

    Without `gt_windows`, per device, time-sorted, each contiguous run of held-out flows
    (consecutive gaps <= lookback_s) is one attack session with window [first held-out
    time - lookback_s, last held-out time] and change_point = first held-out time.
    Stable sessions are non-overlapping lookback_s windows per device that contain no
    held-out flow.

    With `gt_windows` (columns device, label, start_unix, end_unix), each held-out GT attempt
    is one attack session: the device's rows in [start_unix - lookback_s, end_unix], change_point
    = start_unix and `label` kept; an attempt with no rows still yields a session with an empty
    index. Stable windows must also not overlap any GT attempt of that device, whatever its label.

    With `change_points` (columns tag, unix, device; from the manifest, #213), each row is one benign session:
    the rows of that capture session (all of the stream when it carries no session ids) in
    [unix - lookback_s, unix + lookback_s], restricted to the row's device when it names one, with
    change_point = unix. Held-out flows in the window are dropped and counted in `n_excluded_held_out`. Stable windows must not overlap a benign change point of their device either.

    Returns:
        Dicts with `session_type`, `device`, `index` (stream row positions, time-sorted)
        and `change_point` (None for stable sessions); GT attack sessions also carry `label` and benign
        sessions carry `tag`.
    """
    held_out = list(held_out)
    is_held_out = np.isin(stream.y_true, held_out)
    sessions: list[dict[str, Any]] = []
    benign = _benign_sessions(stream, held_out, lookback_s, change_points) if change_points is not None else []
    if gt_windows is not None:
        attempts = gt_windows[gt_windows['label'].isin(held_out)]
        for attempt in attempts.itertuples(index=False):
            rows, times = _device_rows(stream, stream.device == attempt.device)
            in_window = (times >= attempt.start_unix - lookback_s) & (times <= attempt.end_unix)
            sessions.append({
                'session_type': 'attack',
                'device': attempt.device,
                'index': rows[in_window],
                'change_point': float(attempt.start_unix),
                'label': attempt.label,
            })
    for device in pd.unique(stream.device):
        rows, times = _device_rows(stream, stream.device == device)
        held = is_held_out[rows]
        if gt_windows is not None:
            device_gt = gt_windows[gt_windows['device'] == device]
            blocked = list(zip(device_gt['start_unix'], device_gt['end_unix'], strict=True))
            blocked += _benign_spans(change_points, device)
            sessions.extend(_stable_sessions(rows, times, held, device, lookback_s, blocked))
            continue
        held_times = times[held]
        if held_times.size:
            breaks = np.flatnonzero(np.diff(held_times) > lookback_s) + 1
            for burst in np.split(held_times, breaks):
                start, end = float(burst[0]), float(burst[-1])
                in_window = (times >= start - lookback_s) & (times <= end)
                sessions.append({
                    'session_type': 'attack',
                    'device': device,
                    'index': rows[in_window],
                    'change_point': start,
                })
        sessions.extend(_stable_sessions(rows, times, held, device, lookback_s, _benign_spans(change_points, device)))
    return [*sessions, *benign]


def _rates_by_class(flags: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    return {str(c): float(np.mean(flags[y_true == c])) for c in np.unique(y_true)}


def _recall_by_class(
    flags: np.ndarray, y_true: np.ndarray, held_out: Collection[str]
) -> dict[str, dict[str, float | int]]:
    out: dict[str, dict[str, float | int]] = {}
    for cls in held_out:
        mask = y_true == cls
        if mask.any():
            out[str(cls)] = {'recall': float(np.mean(flags[mask])), 'n': int(mask.sum())}
    return out


def _macro(by_class: dict[str, dict[str, float | int]]) -> float | None:
    return float(np.mean([v['recall'] for v in by_class.values()])) if by_class else None


def _recall_metrics(flags: np.ndarray, stream: ScoredSplit, held_out: Collection[str]) -> dict[str, Any]:
    """Per-class, macro and provenance-split unknown recall; the headline uses supported rows when provenance exists."""
    y_true = stream.y_true
    by_class_all = _recall_by_class(flags, y_true, held_out)
    metrics: dict[str, Any] = {
        'unknown_recall_by_class_all': by_class_all,
        'unknown_recall_macro_all': _macro(by_class_all),
    }
    if stream.provenance is None:
        metrics.update(
            unknown_recall_by_class=by_class_all,
            unknown_recall_macro=_macro(by_class_all),
            unknown_recall_by_provenance={},
            unknown_recall_supported=None,
            recall_basis='all',
        )
        return metrics
    supported = stream.provenance == 'supported'
    by_provenance: dict[str, dict[str, dict[str, float | int]]] = {}
    for cls in held_out:
        per_class = {}
        for prov in np.unique(stream.provenance[y_true == cls]):
            mask = (y_true == cls) & (stream.provenance == prov)
            per_class[str(prov)] = {'recall': float(np.mean(flags[mask])), 'n': int(mask.sum())}
        if per_class:
            by_provenance[str(cls)] = per_class
    by_class = _recall_by_class(flags[supported], y_true[supported], held_out)
    held = np.isin(y_true, list(held_out)) & supported
    metrics.update(
        unknown_recall_by_class=by_class,
        unknown_recall_macro=_macro(by_class),
        unknown_recall_by_provenance=by_provenance,
        unknown_recall_supported=float(np.mean(flags[held])) if held.any() else None,
        recall_basis='supported',
    )
    return metrics


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _count_class(by_class: dict[str, dict[str, int]], session: dict[str, Any], detected: bool) -> None:
    if 'label' not in session:
        return
    counts = by_class.setdefault(session['label'], {'sessions': 0, 'detected': 0})
    counts['sessions'] += 1
    counts['detected'] += int(detected)


def _attack_delay(stream: ScoredSplit, flags: np.ndarray, sessions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    delays_s: list[float] = []
    delays_flows: list[float] = []
    n_detected = n_without_flows = 0
    by_class: dict[str, dict[str, int]] = {}
    for session in sessions:
        index = session['index']
        times = stream.timestamp[index]
        result = evaluate_detection_delay(times, flags[index], 'attack', session['change_point'])
        # Attack sessions with no flow at or after the change point; they can never be detected.
        n_without_flows += int(not (times >= session['change_point']).any())
        _count_class(by_class, session, result['detected'])
        if result['detected']:
            n_detected += 1
            delays_s.append(result['delay_seconds'])
            delays_flows.append(result['delay_flows'])
    return {
        'n_attack_sessions': len(sessions),
        'n_detected': n_detected,
        'n_attack_sessions_without_flows': n_without_flows,
        'detected_by_class': by_class,
        'median_delay_s': _median(delays_s),
        'median_delay_flows': _median(delays_flows),
    }


def _benign_delay(stream: ScoredSplit, flags: np.ndarray, sessions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Benign-session metrics (empty without benign sessions); held-out flows were already dropped from each window."""
    if not sessions:
        return {}
    alerts = n_flows = n_alerted = excluded = 0
    delays_s: list[float] = []
    for session in sessions:
        index = session['index']
        times = stream.timestamp[index]
        result = evaluate_detection_delay(times, flags[index], 'benign')
        alerts += result['false_alerts']
        n_flows += result['n_flows']
        excluded += session.get('n_excluded_held_out', 0)
        alerted = times[flags[index] & (times >= session['change_point'])]
        if alerted.size:
            n_alerted += 1
            delays_s.append(float(alerted.min() - session['change_point']))
    return {
        'n_benign_sessions': len(sessions),
        'n_benign_alerted': n_alerted,
        'benign_fa_rate': alerts / n_flows if n_flows else None,
        'median_benign_delay_s': _median(delays_s),
        'n_benign_excluded_held_out': excluded,
    }


def _stable_fa(stream: ScoredSplit, flags: np.ndarray, sessions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    alerts = n_flows = 0
    for session in sessions:
        index = session['index']
        result = evaluate_detection_delay(stream.timestamp[index], flags[index], 'stable')
        alerts += result['false_alerts']
        n_flows += result['n_flows']
    return {'stable_fa_rate': alerts / n_flows if n_flows else None}


def _delay_metrics(stream: ScoredSplit, flags: np.ndarray, sessions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Attack, benign and stable session metrics of one rule's flags."""
    by_type = {kind: [s for s in sessions if s['session_type'] == kind] for kind in ('attack', 'benign', 'stable')}
    return {
        **_benign_delay(stream, flags, by_type['benign']),
        **_attack_delay(stream, flags, by_type['attack']),
        **_stable_fa(stream, flags, by_type['stable']),
    }


def _subset(stream: ScoredSplit, mask: np.ndarray) -> ScoredSplit:
    """Rows of `stream` where `mask` holds, without the feature matrix."""
    return ScoredSplit(
        probas=stream.probas[mask],
        p_values={name: values[mask] for name, values in stream.p_values.items()},
        y_true=stream.y_true[mask],
        device=stream.device[mask],
        timestamp=stream.timestamp[mask],
        provenance=None if stream.provenance is None else stream.provenance[mask],
        session_id=None if stream.session_id is None else stream.session_id[mask],
    )


def _open_world(unknown: np.ndarray, flags: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    """Open-world metrics; AUROC and AUPRC are None when `unknown` holds a single class."""
    if unknown.any() and not unknown.all():
        return evaluate_open_world_novelty(unknown, flags, scores)
    return {
        'precision': float(precision_score(unknown, flags, zero_division=0)),
        'recall': float(recall_score(unknown, flags, zero_division=0)),
        'f1': float(f1_score(unknown, flags, zero_division=0)),
        'auroc': None,
        'auprc': None,
        'alert_burden': float(np.mean(flags)),
    }


def _stream_metrics(
    stream: ScoredSplit,
    flags: np.ndarray,
    scores: np.ndarray,
    held_out: Collection[str],
    names: np.ndarray,
    sessions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Every stream-derived metric of one rule, target and mode on `stream` (pooled or one held-out session)."""
    unknown = np.isin(stream.y_true, list(held_out))
    known = ~unknown
    open_world = _open_world(unknown, flags, scores)
    closed = (
        evaluate_closed_world(stream.y_true[known], names[np.argmax(stream.probas[known], axis=1)])['macro_f1']
        if known.any()
        else None
    )
    return {
        'stream_known_fa': float(np.mean(flags[known])) if known.any() else None,
        'stream_known_fa_by_class': _rates_by_class(flags[known], stream.y_true[known]),
        'unknown_precision': open_world['precision'],
        'unknown_recall': open_world['recall'],
        'unknown_f1': open_world['f1'],
        **_recall_metrics(flags, stream, held_out),
        'auroc': open_world['auroc'],
        'auprc': open_world['auprc'],
        'alert_burden': open_world['alert_burden'],
        'closed_macro_f1': closed,
        **_delay_metrics(stream, flags, sessions),
    }


def evaluate_seed_sessions(
    val: ScoredSplit,
    stream: ScoredSplit,
    held_out: Collection[str],
    class_names: Sequence[str],
    fa_targets: Sequence[float] = DEFAULT_FA_TARGETS,
    lookback_s: float = DEFAULT_LOOKBACK_S,
    gt_windows: pd.DataFrame | None = None,
    change_points: pd.DataFrame | None = None,
    session_days: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Evaluate every rule at every false-alert target and matching mode for one seed, pooled and per session.

    Args:
        val: Known-class validation split used to select thresholds.
        stream: Stream split containing known and held-out flows.
        held_out: Class names that count as unknown.
        class_names: Class name of each `probas` column, in column order. Callers decode
            `model.classes_` through the label encoder; these are the names `y_true` uses.
        fa_targets: Matched false-alert targets on val.
        lookback_s: Session lookback window in seconds.
        gt_windows: Ground-truth attempts (device, label, start_unix, end_unix) that define attack sessions and
            their change points; None builds sessions from the first held-out flow of each burst. A `tag`
            column names the held-out session each attempt belongs to.
        change_points: Benign change points (columns tag, unix, device) that define benign sessions; None builds none.
        session_days: Capture day of each stream session tag; session rows carry it as `day`.

    Returns:
        Pooled rows: one per rule in NOVELTY_RULES, target in fa_targets and mode in FA_MODES, with the threshold,
        per-class val and stream known-class false-alert rates, the classes excluded from the matching,
        stream known-class false-alert rate, open-world, closed-world and session delay
        metrics. Novelty scores for AUROC/AUPRC are 1 - max_softmax (confidence),
        1 - max p-value (conformal) and 1 - max(max_softmax, max p-value) (combined).
        Session rows: the same keys plus `session_id` and the scalar stream-derived metrics of that held-out
        session's rows under the thresholds chosen for the seed; empty when `stream.session_id` is None.
    """
    names = np.asarray(class_names)
    if names.shape[0] != stream.probas.shape[1]:
        raise ValueError(f'class_names has {names.shape[0]} entries for {stream.probas.shape[1]} probability columns')
    sessions = build_sessions(stream, held_out, lookback_s, gt_windows, change_points)
    by_session: dict[str, tuple[np.ndarray, ScoredSplit, list[dict[str, Any]]]] = {}
    if stream.session_id is not None:
        for session_id in sorted(pd.unique(stream.session_id)):
            mask = stream.session_id == session_id
            part = _subset(stream, mask)
            part_gt = gt_windows[gt_windows['tag'] == session_id] if gt_windows is not None else None
            part_points = change_points[change_points['tag'] == session_id] if change_points is not None else None
            by_session[str(session_id)] = (
                mask,
                part,
                build_sessions(part, held_out, lookback_s, part_gt, part_points),
            )

    rows: list[dict[str, Any]] = []
    session_rows: list[dict[str, Any]] = []
    for rule in NOVELTY_RULES:
        scores = novelty_scores(rule, stream)
        for target in fa_targets:
            for fa_mode in FA_MODES:
                chosen = select_thresholds(rule, val.probas, val.p_values, target, fa_mode, val.y_true)
                flags = apply_novelty_rule(rule, stream.probas, stream.p_values, chosen['tau'], chosen['alpha'])
                val_flags = apply_novelty_rule(rule, val.probas, val.p_values, chosen['tau'], chosen['alpha'])
                key = {'rule': rule, 'target_fa': target, 'fa_mode': fa_mode}
                rows.append({
                    **key,
                    'tau': chosen['tau'],
                    'alpha': chosen['alpha'],
                    'val_fa': chosen['achieved_fa'],
                    'val_fa_by_class': _rates_by_class(val_flags, val.y_true),
                    'fa_excluded_classes': chosen.get('excluded_classes', []),
                    **_stream_metrics(stream, flags, scores, held_out, names, sessions),
                })
                for session_id, (mask, part, part_sessions) in by_session.items():
                    metrics = _stream_metrics(part, flags[mask], scores[mask], held_out, names, part_sessions)
                    day = (session_days or {}).get(session_id)
                    session_rows.append({
                        'session_id': session_id,
                        **({'day': day} if day else {}),
                        **key,
                        'n_flows': int(mask.sum()),
                        **{k: v for k, v in metrics.items() if not isinstance(v, (dict, list, str))},
                    })
    return rows, session_rows


def evaluate_seed(
    val: ScoredSplit,
    stream: ScoredSplit,
    held_out: Collection[str],
    class_names: Sequence[str],
    fa_targets: Sequence[float] = DEFAULT_FA_TARGETS,
    lookback_s: float = DEFAULT_LOOKBACK_S,
    gt_windows: pd.DataFrame | None = None,
    change_points: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Pooled rows of `evaluate_seed_sessions`: one per rule, target and false-alert mode."""
    return evaluate_seed_sessions(
        val, stream, held_out, class_names, fa_targets, lookback_s, gt_windows, change_points
    )[0]


def flag_column(rule: str, target: float, mode: str) -> str:
    """Name of the per-flow flag column for a rule, false-alert target and false-alert mode."""
    return f'flag_{rule}_{target}_{mode}'


def build_scores_frame(stream: ScoredSplit, rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Per-flow stream rows with a `flag_<rule>_<target>_<fa_mode>` column for each row of `evaluate_seed`."""
    frame = pd.DataFrame({
        'device': stream.device,
        'timestamp': stream.timestamp,
        'y_true': stream.y_true,
        'max_softmax': np.max(stream.probas, axis=1),
        'max_p': _max_p(stream),
    })
    for row in rows:
        flags = apply_novelty_rule(row['rule'], stream.probas, stream.p_values, row['tau'], row['alpha'])
        frame[flag_column(row['rule'], row['target_fa'], row['fa_mode'])] = flags
    return frame


def _scalar_metrics(table: pd.DataFrame, skip: Collection[str]) -> list[str]:
    return [
        c for c in table.columns if c not in skip and not table[c].map(lambda v: isinstance(v, (dict, list, str))).any()
    ]


def summarize(per_seed: dict[int, list[dict[str, Any]]], per_session: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    One row per rule x target x fa_mode with `<metric>_mean`, `<metric>_std`, `<metric>_min`, `<metric>_max` (between seeds), `<metric>_n` (non-null seeds) and `n_seeds`.

    With a non-empty `per_session` table (columns seed, session_id, the key columns and metrics), each row also
    carries `<metric>_session_std`, the std across sessions of each session's seed-mean (empty with one session),
    and `n_sessions`. When the table has a `day` column spanning two or more days, each row also carries
    `<metric>_day_std`, the std across days of each day's mean over sessions and seeds, and `n_days`.
    """
    table = pd.DataFrame([row for rows in per_seed.values() for row in rows])
    metrics = _scalar_metrics(table, _KEY_COLUMNS)
    table[metrics] = table[metrics].apply(pd.to_numeric)
    grouped = table.groupby(list(_KEY_COLUMNS), sort=False)[metrics].agg(['mean', 'std', 'min', 'max'])
    grouped.columns = [f'{metric}_{stat}' for metric, stat in grouped.columns]
    counts = table.groupby(list(_KEY_COLUMNS), sort=False)[metrics].count()
    for metric in metrics:
        grouped[f'{metric}_n'] = counts[metric]
    grouped['n_seeds'] = table.groupby(list(_KEY_COLUMNS), sort=False).size()
    if per_session is not None and len(per_session):
        keys = list(_KEY_COLUMNS)
        shared = [m for m in _scalar_metrics(per_session, [*keys, 'seed', 'session_id', 'day']) if m in metrics]
        sessions = per_session.copy()
        sessions[shared] = sessions[shared].apply(pd.to_numeric)
        seed_means = sessions.groupby([*keys, 'session_id'], sort=False)[shared].mean().reset_index()
        by_key = seed_means.groupby(keys, sort=False)
        session_std = by_key[shared].std()
        for metric in shared:
            grouped[f'{metric}_session_std'] = session_std[metric]
        grouped['n_sessions'] = by_key.size()
        if 'day' in sessions and sessions['day'].nunique() >= 2:
            by_day = sessions.groupby([*keys, 'day'], sort=False)[shared].mean().reset_index().groupby(keys, sort=False)
            day_std = by_day[shared].std()
            for metric in shared:
                grouped[f'{metric}_day_std'] = day_std[metric]
            grouped['n_days'] = by_day.size()
    return grouped.reset_index()


def write_results(
    out_dir: Path,
    config: dict,
    per_seed: dict[int, list[dict[str, Any]]],
    scores: dict[int, pd.DataFrame],
    per_session: dict[int, list[dict[str, Any]]] | None = None,
) -> None:
    """
    Write the results layout under out_dir.

    Files: `config.json`, `seed_<k>/metrics.json`, `seed_<k>/scores.parquet`, `summary.csv` and, when `per_session`
    (seed to rows from `evaluate_seed_sessions`) has rows, the long table `per_session.csv`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2, default=str))
    for seed, rows in per_seed.items():
        seed_dir = out_dir / f'seed_{seed}'
        seed_dir.mkdir(exist_ok=True)
        (seed_dir / 'metrics.json').write_text(json.dumps(rows, indent=2))
        scores[seed].to_parquet(seed_dir / 'scores.parquet', index=False)
    session_table = pd.DataFrame([{'seed': seed, **row} for seed, rows in (per_session or {}).items() for row in rows])
    if len(session_table):
        session_table.to_csv(out_dir / 'per_session.csv', index=False)
    summarize(per_seed, session_table).to_csv(out_dir / 'summary.csv', index=False)


def make_run_id() -> str:
    """Return `<UTC YYYYmmddTHHMMSSZ>-<git short sha or 'nogit'>`."""
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    try:
        sha = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        sha = ''
    return f'{stamp}-{sha or "nogit"}'
