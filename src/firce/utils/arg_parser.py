import argparse

from pathlib import Path

from firce.utils.config import CEType, ModelType, ModelVariant, MonitorType
from firce.utils.names import NOVELTY_RULES


def _drift_threshold(value: str) -> float:
    """Parse --driftThreshold and require it to lie in [0, 1)."""
    parsed = float(value)
    if not (0.0 <= parsed < 1.0):
        raise argparse.ArgumentTypeError(f'must be in [0, 1), got {value}')
    return parsed


def _guarded_holdout(value: str) -> float:
    """Parse --guardedHoldout and require it to lie in (0, 1)."""
    parsed = float(value)
    if not (0.0 < parsed < 1.0):
        raise argparse.ArgumentTypeError(f'must be in (0, 1), got {value}')
    return parsed


def parse_sim_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse command-line arguments for CE simulation. Includes flags to enable PCA, file logging, and debug mode.

    Args:
        argv: Arguments to parse; None reads ``sys.argv``.

    Returns:
        argparse.Namespace: Parsed CLI arguments including paths, model/CE config, and flags.
    """
    p = argparse.ArgumentParser(description='CE sim: seed log and process CE flows')
    p.add_argument('aggregated_file', type=Path)
    p.add_argument('flows_file', type=Path)
    p.add_argument('--log', type=Path, default=Path('ce_log.csv.gz'))
    p.add_argument('--chunk_size', '--chunkSize', type=int, default=1000)
    p.add_argument('--max_rows', '--maxRows', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--runNum', type=int, default=0)
    p.add_argument('--use-pca', '--usePCA', action='store_true', help='Enable PCA during CE simulation')
    p.add_argument('--log2File', action='store_true', help='Enable logging output to file')
    p.add_argument('--modelVariant', type=ModelVariant, choices=list(ModelVariant), default='knn')
    p.add_argument('--modelType', type=ModelType, choices=list(ModelType), default='binary')
    p.add_argument(
        '--ceType',
        type=CEType,
        choices=list(CEType),
        default='cce',
        help="Type of conformal evaluator to use; 'none' disables CE and retraining",
    )
    p.add_argument('--debug', action='store_true', help='Enable debug logging')
    p.add_argument(
        '--useCircularLogger',
        action='store_true',
        help='Use in-memory circular logger instead of disk-based RollingCSV',
    )
    p.add_argument(
        '--useASC', action='store_true', help='Use adaptive significance value controller for CE drift detection'
    )
    p.add_argument('--useSVM', action='store_true', help='Use SVM model for CEs')
    p.add_argument('--useAC', action='store_true', help='Use adaptive chunking')
    p.add_argument('--unsw', action='store_true', help='Use UNSW-NB15 dataset format (default is DFAIR 2024)')
    p.add_argument('--useMLP', action='store_true', help='Use MLP model for CEs')
    p.add_argument(
        '--monitorType',
        type=MonitorType,
        choices=list(MonitorType),
        default='ce',
        help='Runtime drift monitor backend to use',
    )
    p.add_argument(
        '--cadeDims',
        type=int,
        nargs='+',
        default=None,
        help='CADE encoder dims, e.g. --cadeDims 96 512 128 32',
    )
    p.add_argument(
        '--cadeMargin',
        type=float,
        default=10.0,
        help='CADE contrastive margin',
    )
    p.add_argument(
        '--cadeMadThreshold',
        type=float,
        default=3.5,
        help='CADE MAD-based anomaly threshold',
    )
    p.add_argument(
        '--cadeMinDriftRatio',
        type=float,
        default=0.05,
        help='CADE chunk drift ratio threshold',
    )
    p.add_argument(
        '--cadeMinDriftCount',
        type=int,
        default=1,
        help='CADE chunk drift count threshold',
    )
    p.add_argument(
        '--cadeBatchSize',
        type=int,
        default=64,
        help='CADE contrastive AE batch size',
    )
    p.add_argument(
        '--cadeEpochs',
        type=int,
        default=250,
        help='CADE contrastive AE epochs',
    )
    p.add_argument(
        '--cadeLr',
        type=float,
        default=1e-3,
        help='CADE contrastive AE learning rate',
    )
    p.add_argument(
        '--cadeLambda1',
        type=float,
        default=1e-1,
        help='CADE contrastive loss lambda_1',
    )
    p.add_argument(
        '--cadeSimilarRatio',
        type=float,
        default=0.25,
        help='CADE similar pair ratio',
    )
    p.add_argument(
        '--cadeDisplayInterval',
        type=int,
        default=10,
        help='CADE training log interval',
    )
    p.add_argument(
        '--cadeForceRetrain',
        action='store_true',
        help='Force retraining CADE weights even if a weights file exists',
    )
    p.add_argument(
        '--cadeWeightsPath',
        type=str,
        default=None,
        help='Optional path to CADE weights file',
    )
    p.add_argument(
        '--cadeDevice',
        type=str,
        default='/CPU:0',
        help='Optional device for CADE to run on',
    )
    p.add_argument(
        '--pipeline',
        type=str,
        choices=['simulation', 'streaming'],
        default='simulation',
        help='Pipeline mode to run.',
    )
    p.add_argument('--labelColumn', type=str, default=None, help='Dataset label column to map to canonical MC_Label')
    p.add_argument(
        '--heldOut',
        type=str,
        nargs='+',
        default=[],
        help='Canonical class names excluded from training and calibration but kept in the evaluation stream',
    )
    p.add_argument(
        '--driftThreshold',
        type=_drift_threshold,
        default=0.0,
        help='CE chunk drift threshold tau_d in [0, 1): a chunk drifts when its flagged-row fraction exceeds it '
        '(default 0.0 = any flagged row)',
    )
    p.add_argument(
        '--guarded',
        action='store_true',
        help='Guarded maintenance: score each retrained candidate against the incumbent on a held-out tail of the '
        'retrain buffer, then promote or defer it, and roll back a promotion that regresses on the next slice',
    )
    p.add_argument(
        '--guardedHoldout',
        type=_guarded_holdout,
        default=0.2,
        help='Newest fraction of the retrain buffer held out to score candidate and incumbent, in (0, 1) (default 0.2)',
    )
    p.add_argument(
        '--guardedDelta',
        type=float,
        default=0.0,
        help='Macro-F1 margin the candidate must reach over the incumbent to be promoted (default 0.0)',
    )
    p.add_argument('--novelty', action='store_true', help='Enable novelty detection')
    p.add_argument('--noveltyTau', type=float, default=0.6, help='Novelty tau threshold in [0, 1]')
    p.add_argument('--noveltyAlpha', type=float, default=0.3, help='Novelty alpha in [0, 1]')
    p.add_argument(
        '--noveltyRule',
        type=str,
        choices=NOVELTY_RULES,
        default='combined',
        help='Unknown-detection rule: confidence-only, conformal-only, combined, margin-only or entropy-only',
    )
    p.add_argument(
        '--noveltySelectiveMode',
        type=str,
        choices=['sampled', 'unknown_only', 'windowed'],
        default='unknown_only',
        help='Selective explanation mode for novelty detection',
    )
    p.add_argument(
        '--noveltyExplainMethod',
        type=str,
        choices=['shap', 'lime'],
        default='shap',
        help='Explanation method for novelty detection',
    )
    p.add_argument(
        '--noveltyLlmBackendType',
        type=str,
        default=None,
        help='Optional LLM backend type for novelty reporting',
    )
    return p.parse_args(argv)


if __name__ == '__main__':
    raise NotImplementedError('This module is not intended to be run directly. ')
