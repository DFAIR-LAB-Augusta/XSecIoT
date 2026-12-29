"""Command line for the Direction 3 experiment driver: `python -m firce.experiments`."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys

from pathlib import Path

from firce.experiments.driver import ExperimentOptions, run_experiment
from firce.experiments.presets import PRESETS


def build_parser() -> argparse.ArgumentParser:
    """Build the driver's argument parser."""
    parser = argparse.ArgumentParser(prog='python -m firce.experiments', description=__doc__)
    parser.add_argument('--preset', choices=sorted(PRESETS), required=True)
    parser.add_argument('--dataPath', type=Path, default=None, help='Override the preset dataset path')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--heldOut', nargs='+', default=None, help='Held-out class names (default: the preset)')
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--modelVariant', default='rf')
    parser.add_argument('--ceType', default='ice')
    parser.add_argument('--useMLP', action='store_true', help='Use the multiclass MLP as the conformal model')
    parser.add_argument('--studyB', action='store_true', help='Explanation latency and stability')
    parser.add_argument('--studyBSamples', type=int, default=50)
    parser.add_argument('--studyBExplainer', choices=['shap', 'lime', 'both'], default='shap')
    parser.add_argument(
        '--studyBNoiseScales',
        type=float,
        nargs='+',
        default=[0.05, 0.1, 0.25],
        help='Study B noise scales s (sigma = s x train std)',
    )
    parser.add_argument('--studyC', action='store_true', help='Template (and LLM) reports')
    parser.add_argument('--noveltyLlmBackendType', default=None)
    parser.add_argument('--noveltyLlmModelPath', default=None)
    parser.add_argument('--noveltyLlmModels', nargs='+', default=[], help='Manifest model names, one Study C arm each')
    parser.add_argument('--noveltyPromptStrategies', nargs='+', choices=['zero_shot', 'few_shot', 'cot'], default=None)
    parser.add_argument('--runId', default=None, help='Reuse out/<preset>/<runId>, skipping finished LLM arms')
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, run the experiment and print the run directory."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.studyC:
        given = [
            flag
            for flag, dest in (
                ('--noveltyLlmModels', 'noveltyLlmModels'),
                ('--noveltyPromptStrategies', 'noveltyPromptStrategies'),
                ('--noveltyLlmBackendType', 'noveltyLlmBackendType'),
                ('--noveltyLlmModelPath', 'noveltyLlmModelPath'),
            )
            if getattr(args, dest) != parser.get_default(dest)
        ]
        if given:
            parser.error(f'{", ".join(given)} only take effect with --studyC; add --studyC or drop the flag')
    elif args.noveltyLlmBackendType is not None and args.noveltyLlmModels:
        parser.error('--noveltyLlmBackendType and --noveltyLlmModels cannot be combined')
    preset = PRESETS[args.preset]
    if args.dataPath is not None:
        preset = dataclasses.replace(preset, path=str(args.dataPath.resolve()))
    options = ExperimentOptions(
        held_out=args.heldOut,
        model_variant=args.modelVariant,
        ce_type=args.ceType,
        use_mlp=args.useMLP,
        study_b=args.studyB,
        study_c=args.studyC,
        study_b_samples=args.studyBSamples,
        study_b_explainer=args.studyBExplainer,
        study_b_noise_scales=tuple(args.studyBNoiseScales),
        llm_backend_type=args.noveltyLlmBackendType,
        llm_model_path=args.noveltyLlmModelPath,
        llm_models=tuple(args.noveltyLlmModels),
        llm_strategies=tuple(args.noveltyPromptStrategies or ['zero_shot']),
        run_id=args.runId,
    )
    run_dir = run_experiment(preset, args.seeds, args.out, options)
    config = json.loads((run_dir / 'config.json').read_text())
    if config.get('provisional'):
        print(
            f'WARNING: provisional manifest assignment ({", ".join(config["provisional_sessions"])}); '
            'results are not final',
            file=sys.stderr,
        )
    for line in config.get('loader_report_lines', []):
        print(line, file=sys.stderr)
    print(f'peak RSS {config["peak_rss_kb"]} kB', file=sys.stderr)
    print(run_dir)


if __name__ == '__main__':
    main()
