"""Aggregate per-seed Study C summaries into one LLM-vs-template comparison and a #174 comment draft (#219)."""

import argparse
import json
import re
import statistics

from collections.abc import Sequence
from pathlib import Path
from typing import Any

METRICS = (
    'cls_correct_rate',
    'device_correct_rate',
    'timing_correct_rate',
    'novelty_call_accuracy',
    'nearest_class_accuracy',
    'parsed_rate',
    'naming_rate',
)
COST_FIELDS = ('time_s', 'prompt_tokens', 'generated_tokens', 'gpu_peak_bytes')
TEMPLATE = 'template'
SUMMARY_NAME = 'study_c_summary.json'
_SEED_DIR = re.compile(r'^seed_(\d+)$')


def _rate(counts: dict[str, int] | None, n_rows: int) -> float | None:
    if counts is None or not n_rows:
        return None
    return counts['correct'] / n_rows


def _arm_values(stats: dict[str, Any]) -> dict[str, Any]:
    n_rows = stats['n_rows']
    n_parsed = stats.get('n_parsed')
    return {
        'n_rows': n_rows,
        'n_parsed': n_parsed,
        'cls_correct_rate': _rate(stats.get('cls'), n_rows),
        'device_correct_rate': _rate(stats.get('device'), n_rows),
        'timing_correct_rate': _rate(stats.get('timing'), n_rows),
        'novelty_call_accuracy': stats.get('novelty_call_accuracy'),
        'nearest_class_accuracy': stats.get('nearest_class_accuracy'),
        'naming_rate': stats.get('naming_rate'),
        'parsed_rate': None if n_parsed is None or not n_rows else n_parsed / n_rows,
        'cost': {field: ((stats.get('cost') or {}).get(field) or {}).get('mean') for field in COST_FIELDS},
    }


def _across_seeds(values: list[float | None]) -> dict[str, Any]:
    used = [v for v in values if v is not None]
    return {
        'mean': sum(used) / len(used) if used else None,
        'std': statistics.stdev(used) if len(used) > 1 else None,
        'min': min(used) if used else None,
        'max': max(used) if used else None,
        'n_seeds_used': len(used),
    }


def load_seed_runs(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """
    Read one entry per seed from run dirs or study_c_summary.json paths.

    Each entry has `seed`, `summary`, and `config` (the run's config.json, or {} when absent). A run dir
    contributes every `seed_*/study_c_summary.json` it holds.
    """
    runs: list[dict[str, Any]] = []
    for path in paths:
        if path.is_dir():
            summaries = sorted(path.glob(f'seed_*/{SUMMARY_NAME}'))
            if not summaries:
                raise FileNotFoundError(f'no seed_*/{SUMMARY_NAME} under {path}')
        else:
            summaries = [path]
        for summary_path in summaries:
            match = _SEED_DIR.match(summary_path.parent.name)
            if match is None:
                raise ValueError(f'cannot read a seed from the directory name of {summary_path}')
            config_path = summary_path.parent.parent / 'config.json'
            runs.append({
                'seed': int(match.group(1)),
                'summary': json.loads(summary_path.read_text()),
                'config': json.loads(config_path.read_text()) if config_path.exists() else {},
            })
    seeds = [run['seed'] for run in runs]
    duplicates = sorted({s for s in seeds if seeds.count(s) > 1})
    if duplicates:
        raise ValueError(f'seed(s) given more than once: {duplicates}')
    return sorted(runs, key=lambda run: run['seed'])


def aggregate(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build the comparison: per arm, per-seed metrics, mean, SD and min-max across seeds, and missing seeds.

    `consistency` holds the same statistics per model, for its agreement across prompt strategies.
    """
    seeds = [run['seed'] for run in runs]
    per_arm: dict[str, dict[int, dict[str, Any]]] = {TEMPLATE: {}}
    for run in runs:
        summary = run['summary']
        if summary.get(TEMPLATE) is not None:
            per_arm[TEMPLATE][run['seed']] = _arm_values(summary[TEMPLATE])
        for arm, stats in (summary.get('llm') or {}).items():
            per_arm.setdefault(arm, {})[run['seed']] = _arm_values(stats)
    arms: dict[str, Any] = {}
    for arm, by_seed in per_arm.items():
        metrics = {}
        for metric in METRICS:
            values = [by_seed[s][metric] if s in by_seed else None for s in seeds]
            metrics[metric] = {'per_seed': dict(zip(map(str, seeds), values, strict=True)), **_across_seeds(values)}
        arms[arm] = {
            'seeds_present': [s for s in seeds if s in by_seed],
            'seeds_missing': [s for s in seeds if s not in by_seed],
            'n_rows': {str(s): by_seed[s]['n_rows'] for s in seeds if s in by_seed},
            'n_parsed': {str(s): by_seed[s]['n_parsed'] for s in seeds if s in by_seed},
            'metrics': metrics,
            'cost': {
                field: {
                    'per_seed': dict(
                        zip(
                            map(str, seeds),
                            [by_seed[s]['cost'][field] if s in by_seed else None for s in seeds],
                            strict=True,
                        )
                    ),
                    **_across_seeds([by_seed[s]['cost'][field] if s in by_seed else None for s in seeds]),
                }
                for field in COST_FIELDS
            },
        }
    models = sorted({m for run in runs for m in (run['summary'].get('consistency') or {})})
    consistency = {}
    for model in models:
        values = [(run['summary'].get('consistency') or {}).get(model) for run in runs]
        consistency[model] = {'per_seed': dict(zip(map(str, seeds), values, strict=True)), **_across_seeds(values)}
    runs_info = [
        {
            'seed': run['seed'],
            'git_sha': run['config'].get('git_sha'),
            'models': sorted({a['model'] for a in run['config'].get('llm_arms', [])}),
            'hub_ids': sorted({a['hub_id'] for a in run['config'].get('llm_arms', []) if a.get('hub_id')}),
            'arms': [a['arm'] for a in run['config'].get('llm_arms', [])],
        }
        for run in runs
    ]
    return {'seeds': seeds, 'runs': runs_info, 'arms': arms, 'consistency': consistency}


def _fmt(value: float | None) -> str:
    return 'n/a' if value is None else f'{value:.3f}'


def _cell(metric: dict[str, Any], seeds: Sequence[int]) -> str:
    if not metric['n_seeds_used']:
        return 'n/a'
    per_seed = ', '.join(f'{s}: {_fmt(metric["per_seed"][str(s)])}' for s in seeds)
    return (
        f'{_fmt(metric["mean"])} [{_fmt(metric["min"])}-{_fmt(metric["max"])}] (n={metric["n_seeds_used"]}; {per_seed})'
    )


def _rows_cell(data: dict[str, Any]) -> str:
    n_rows = data['n_rows']
    if not n_rows:
        return 'n/a'
    per_seed = ', '.join(f'{s}: {n}' for s, n in n_rows.items())
    return f'{sum(n_rows.values())} ({per_seed})'


def _parsed_cell(data: dict[str, Any]) -> str:
    n_rows, n_parsed = data['n_rows'], data['n_parsed']
    if not n_rows or any(n is None for n in n_parsed.values()):
        return 'n/a'
    per_seed = ', '.join(f'{s}: {n_parsed[s]}/{n}' for s, n in n_rows.items())
    return f'{sum(n_parsed.values())}/{sum(n_rows.values())} ({per_seed})'


def render_table(comparison: dict[str, Any]) -> str:
    """Render the comparison as a Markdown table, one row per arm; row counts come before the metric columns."""
    seeds = comparison['seeds']
    header = ['arm', 'seeds missing', 'n_rows', 'n_parsed/n_rows', *METRICS]
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for arm, data in comparison['arms'].items():
        missing = ', '.join(map(str, data['seeds_missing'])) or '-'
        cells = [_cell(data['metrics'][m], seeds) for m in METRICS]
        counts = [_rows_cell(data), _parsed_cell(data)]
        lines.append('| ' + ' | '.join([arm, missing, *counts, *cells]) + ' |')
    return '\n'.join(lines) + '\n'


def render_cost_table(comparison: dict[str, Any]) -> str:
    """Render the per-report cost as a Markdown table: each cell is the mean over seeds of the per-seed mean [min-max]."""
    seeds = comparison['seeds']
    header = ['arm', *COST_FIELDS]
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for arm, data in comparison['arms'].items():
        cells = [_cell(data['cost'][f], seeds) for f in COST_FIELDS]
        lines.append('| ' + ' | '.join([arm, *cells]) + ' |')
    return '\n'.join(lines) + '\n'


def render_consistency_table(comparison: dict[str, Any]) -> str:
    """Render each model's agreement across its prompt strategies as a Markdown table."""
    seeds = comparison['seeds']
    lines = ['| model | consistency |', '|---|---|']
    lines += [f'| {model} | {_cell(metric, seeds)} |' for model, metric in comparison['consistency'].items()]
    return '\n'.join(lines) + '\n'


def render_comparison_md(comparison: dict[str, Any]) -> str:
    """Render the full comparison document."""
    note = (
        'Cells are mean [min-max] over the seeds with a value (n = seeds used), then each seed. '
        'cls/device/timing are correct counts over n_rows; a null accuracy is skipped and a missing arm is not imputed.'
    )
    return f'# Study C: LLM arms vs template\n\nSeeds: {", ".join(map(str, comparison["seeds"]))}\n\n{note}\n\n{render_table(comparison)}\n## Cost per report\n\n{render_cost_table(comparison)}\n## Consistency across strategies\n\n{render_consistency_table(comparison)}'


def render_174_comment(comparison: dict[str, Any]) -> str:
    """Draft the #174 comment. Nothing is posted; the user reviews it first."""
    runs = '\n'.join(
        f'- seed {r["seed"]}: git {r["git_sha"] or "unknown"}, models: {", ".join(r["models"]) or "none"}'
        f' (checkpoints: {", ".join(r["hub_ids"]) or "none"})'
        for r in comparison['runs']
    )
    return (
        '## Study C: LLM claim reports vs the template (draft)\n\n'
        f'Seeds: {", ".join(map(str, comparison["seeds"]))}\n\n'
        f'{runs}\n\n'
        f'{render_table(comparison)}\n'
        'The template stays the deliverable unless an arm beats it on nearest_class_accuracy and '
        'novelty_call_accuracy.\n'
    )


def write_outputs(runs: Sequence[dict[str, Any]], out: Path) -> dict[str, Any]:
    """Write the comparison JSON, the comparison Markdown and the #174 draft under `out` only."""
    comparison = aggregate(runs)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'study_c_comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    (out / 'study_c_comparison.md').write_text(render_comparison_md(comparison))
    (out / 'study_c_174_comment.md').write_text(render_174_comment(comparison))
    return comparison


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path, help='run dirs or seed_*/study_c_summary.json files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    write_outputs(load_seed_runs(args.paths), args.out)


if __name__ == '__main__':
    main()
