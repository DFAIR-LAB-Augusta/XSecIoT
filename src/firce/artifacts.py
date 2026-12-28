"""Artifact filenames and the one loader for trained CE artifacts (scaler, PCA, model, label encoder)."""

from __future__ import annotations

import logging

from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import torch

from firce.models.feedforward_binary import FeedForwardBinary
from firce.models.feedforward_multiclass import FeedForwardMulticlass

if TYPE_CHECKING:
    from firce.utils.config import ModelType, ModelVariant

logger = logging.getLogger(__name__)

FEEDFORWARD = 'feedforward'


def _value(member: Any) -> str:
    return str(getattr(member, 'value', member))


def artifact_suffix(model_type: ModelType | str) -> str:
    """Return the filename suffix for a model type ('binary' or 'multi')."""
    return 'binary' if _value(model_type) == 'binary' else 'multi'


def scaler_name(model_type: ModelType | str) -> str:
    return f'scaler_{artifact_suffix(model_type)}.pkl'


def pca_name(model_type: ModelType | str) -> str:
    return f'pca_{artifact_suffix(model_type)}.pkl'


def label_encoder_name() -> str:
    return 'label_encoder_multi.pkl'


def model_name(model_type: ModelType | str, model_variant: ModelVariant | str) -> str:
    """Return the model filename: a torch checkpoint for feedforward, a pickle otherwise."""
    variant = _value(model_variant)
    ext = 'pt' if variant == FEEDFORWARD else 'pkl'
    return f'{variant}_model_{artifact_suffix(model_type)}.{ext}'


def load_artifacts(
    model_dir: Path | str,
    model_type: ModelType | str,
    model_variant: ModelVariant | str,
    use_pca: bool,
    device: Any,
) -> tuple[Any, Any, Any, Any]:
    """
    Load scaler, PCA, model and label encoder from a trained-artifact directory.

    Args:
        model_dir: Directory holding the trainers' output.
        model_type: Binary or multiclass.
        model_variant: Model variant; feedforward is rebuilt from its torch checkpoint.
        use_pca: Load the PCA only when True.
        device: Device the feedforward model is moved to.

    Returns:
        Tuple of scaler, pca (None if unused), model, and label encoder (None for binary).
    """
    model_dir = Path(model_dir)
    binary = artifact_suffix(model_type) == 'binary'
    scaler = joblib.load(model_dir / scaler_name(model_type))
    pca = joblib.load(model_dir / pca_name(model_type)) if use_pca else None
    label_encoder = None if binary else joblib.load(model_dir / label_encoder_name())

    model_file = model_dir / model_name(model_type, model_variant)
    if _value(model_variant) != FEEDFORWARD:
        return scaler, pca, joblib.load(model_file), label_encoder

    logger.debug('Loading Torch checkpoint from %s to CPU', model_file)
    ckpt = torch.load(model_file, map_location='cpu')
    input_dim = int(ckpt.get('input_dim'))
    p_drop = float(ckpt.get('dropout', 0.3))
    if binary:
        logger.debug('Rebuilding FeedForwardBinary(input_dim=%s, p_drop=%s)', input_dim, p_drop)
        model = FeedForwardBinary(input_dim=input_dim, p_drop=p_drop)
    else:
        num_classes = int(ckpt['num_classes'])
        logger.debug(
            'Rebuilding FeedForwardMulticlass(input_dim=%s, num_classes=%s, p_drop=%s)', input_dim, num_classes, p_drop
        )
        model = FeedForwardMulticlass(input_dim=input_dim, num_classes=num_classes, p_drop=p_drop)
    missing, unexpected = model.load_state_dict(ckpt['state_dict'], strict=False)
    if missing:
        logger.debug('Missing keys when loading state_dict: %s', missing)
    if unexpected:
        logger.debug('Unexpected keys when loading state_dict: %s', unexpected)
    model.to(device)
    model.eval()
    logger.debug('Torch model ready on device=%s', device)
    return scaler, pca, model, label_encoder
