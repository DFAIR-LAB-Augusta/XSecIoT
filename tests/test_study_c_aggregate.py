import json

from pathlib import Path
from typing import Any

import pytest

from firce.experiments.aggregate_study_c import load_seed_runs, main

COUNTS = {'correct': 0, 'incorrect': 10, 'unsupported': 0, 'not_claimed': 0}


def _stats(correct: int, novelty: float | None, nearest: float | None, **extra: Any) -> dict[str, Any]:
    return {
        'n_rows': 10,
        'n_attempt_matched': 10,
        'cls': {**COUNTS, 'correct': correct, 'incorrect': 10 - correct},
        'device': {**COUNTS, 'not_claimed': 10, 'incorrect': 0},
        'timing': None,
        'novelty_call_accuracy': novelty,
        'nearest_class_accuracy': nearest,
        **extra,
    }


def _run(root: Path, name: str, seed: int, summary: dict[str, Any], sha: str = 'abc123') -> Path:
    run = root / name
    (run / f'seed_{seed}').mkdir(parents=True)
    (run / f'seed_{seed}' / 'study_c_summary.json').write_text(json.dumps(summary))
    arms = [{'arm': 'm1:cot', 'model': 'm1', 'hub_id': 'org/fixture-model-xyz', 'strategy': 'cot'}]
    (run / 'config.json').write_text(json.dumps({'seeds': [seed], 'git_sha': sha, 'llm_arms': arms}))
    return run


@pytest.fixture
def runs(tmp_path: Path) -> list[Path]:
    arm = _stats(5, 0.8, 0.4, n_parsed=9, paths={'json': 9})
    other = _stats(7, None, 0.6, n_parsed=10, paths={'json': 10})
    return [
        _run(tmp_path, 'p-seed1', 1, {'template': _stats(0, 1.0, 0.0), 'llm': {'m1:cot': arm, 'm2:cot': other}}),
        _run(
            tmp_path,
            'p-seed2',
            2,
            {'template': _stats(0, 1.0, 0.0), 'llm': {'m1:cot': _stats(7, 0.6, 0.2, n_parsed=10)}},
        ),
    ]


def test_comparison_across_seeds(runs: list[Path], tmp_path: Path) -> None:
    out = tmp_path / 'out'
    main([*map(str, runs), '--out', str(out)])
    data = json.loads((out / 'study_c_comparison.json').read_text())
    arm = data['arms']['m1:cot']['metrics']
    assert arm['cls_correct_rate']['per_seed'] == {'1': 0.5, '2': 0.7}
    assert arm['cls_correct_rate']['mean'] == pytest.approx(0.6)
    assert (arm['nearest_class_accuracy']['min'], arm['nearest_class_accuracy']['max']) == (0.2, 0.4)
    assert arm['parsed_rate']['per_seed'] == {'1': 0.9, '2': 1.0}
    assert arm['timing_correct_rate']['n_seeds_used'] == 0
    assert data['arms']['template']['metrics']['novelty_call_accuracy']['mean'] == 1.0
    assert (out / 'study_c_comparison.md').read_text().startswith('# Study C')


def test_null_accuracy_is_skipped_and_missing_arm_not_imputed(runs: list[Path], tmp_path: Path) -> None:
    main([*map(str, runs), '--out', str(tmp_path / 'out')])
    data = json.loads((tmp_path / 'out' / 'study_c_comparison.json').read_text())
    m2 = data['arms']['m2:cot']
    assert m2['seeds_missing'] == [2]
    assert m2['metrics']['nearest_class_accuracy']['per_seed'] == {'1': 0.6, '2': None}
    assert m2['metrics']['nearest_class_accuracy']['n_seeds_used'] == 1
    assert m2['metrics']['novelty_call_accuracy']['n_seeds_used'] == 0
    assert m2['metrics']['novelty_call_accuracy']['mean'] is None


def test_accepts_summary_paths(runs: list[Path], tmp_path: Path) -> None:
    summaries = [next(run.glob('seed_*/study_c_summary.json')) for run in runs]
    assert [r['seed'] for r in load_seed_runs(summaries)] == [1, 2]
    assert load_seed_runs(summaries)[0]['config']['git_sha'] == 'abc123'


def test_174_draft(runs: list[Path], tmp_path: Path) -> None:
    out = tmp_path / 'out'
    main([*map(str, runs), '--out', str(out)])
    text = (out / 'study_c_174_comment.md').read_text()
    assert 'abc123' in text
    assert 'm1' in text
    assert 'org/fixture-model-xyz' in text
    template_row = next(line for line in text.splitlines() if line.startswith('| template |'))
    assert '| 20 (1: 10, 2: 10) | n/a |' in template_row
    m1_row = next(line for line in text.splitlines() if line.startswith('| m1:cot |'))
    assert '| 20 (1: 10, 2: 10) | 19/20 (1: 9/10, 2: 10/10) |' in m1_row
    assert 'Seeds: 1, 2' in text
    assert '| m1:cot |' in text
    assert (
        'template stays the deliverable unless an arm beats it on nearest_class_accuracy and novelty_call_accuracy'
        in text
    )
    assert sorted(p.name for p in out.iterdir()) == [
        'study_c_174_comment.md',
        'study_c_comparison.json',
        'study_c_comparison.md',
    ]


def test_duplicate_seed_rejected(runs: list[Path]) -> None:
    with pytest.raises(ValueError, match='more than once'):
        load_seed_runs([runs[0], runs[0]])
