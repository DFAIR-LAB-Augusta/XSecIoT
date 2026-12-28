# src/firce/conformalEval/utils
import copy
import inspect
import logging

from pathlib import Path
from typing import Any

import numpy as np
import toml

from sklearn.base import BaseEstimator
from sklearn.base import clone as sk_clone

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

logger = logging.getLogger(__name__)


def clone_model(model: Any) -> Any:
    """
    Return a fresh, unfitted copy of ``model``, dispatching on what the model supports.

    Precedence:
      1) ``model.clone()`` when the model defines one (custom models).
      2) ``xgboost.XGBClassifier`` via its constructor + ``get_params()``.
      3) ``sklearn.base.clone`` for scikit-learn estimators.
      4) Reconstruction from ``get_params()`` and the constructor signature.
      5) ``copy.deepcopy`` (e.g. torch modules).

    Args:
        model: The estimator or model instance to clone.

    Returns:
        A new, unfitted instance of the same model (or a functionally equivalent one).
    """
    if callable(getattr(model, 'clone', None)):
        return model.clone()
    if XGBClassifier is not None and isinstance(model, XGBClassifier):
        return XGBClassifier(**model.get_params())
    if isinstance(model, BaseEstimator):
        return sk_clone(model)
    if callable(getattr(model, 'get_params', None)):
        params = model.get_params(deep=True)
        sig = inspect.signature(model.__class__)
        return model.__class__(**{k: v for k, v in params.items() if k in sig.parameters})
    return copy.deepcopy(model)


def compute_nonconformity_scores(probas, true_labels, class_list):
    """
    Compute nonconformity scores as 1 - P(true_label) for each sample.

    Args:
        probas (np.ndarray): Predicted probabilities (n_samples, n_classes)
        true_labels (np.ndarray): Array of true class labels
        class_list (np.ndarray): Ordered list of class labels (from model.classes_)

    Returns:
        np.ndarray: Array of nonconformity scores
    """
    label_indices = np.array([np.where(class_list == label)[0][0] for label in true_labels])
    return 1.0 - probas[np.arange(len(probas)), label_indices]


def compute_p_values(scores, preds, calibration_scores):
    """
    Compute p-values by comparing prediction nonconformity scores to calibration scores.

    Args:
        scores (np.ndarray): Nonconformity scores for test predictions
        preds (np.ndarray): Predicted labels
        calibration_scores (Dict[Any, np.ndarray]): Calibration score distribution per class

    Returns:
        np.ndarray: Array of p-values
    """
    p_values = np.empty_like(scores)
    for i, cls in enumerate(preds):
        calib = calibration_scores[cls]
        p_values[i] = (np.sum(calib >= scores[i]) + 1) / (len(calib) + 1)
    return p_values


def compute_class_thresholds(calibration_scores, significance):
    """
    Compute per-class rejection thresholds from calibration scores.

    Args:
        calibration_scores (Dict[Any, np.ndarray]): Per-class calibration scores
        significance (float): Rejection significance level (e.g., 0.05)

    Returns:
        Dict[Any, float]: Per-class thresholds
    """
    return {cls: float(np.quantile(scores, 1 - significance)) for cls, scores in calibration_scores.items()}


def pick_average_strategy(y) -> str:
    """
    Choose the appropriate sklearn `average` argument for precision/recall/F1
    given the label set actually present.

    Only literal {0, 1} label sets are treated as conventional binary
    classification (average='binary', which requires a determinable
    pos_label). Any other 2-unique-value label set (e.g. a string-labeled
    2-of-K subset of a multiclass problem, as constructed when holding one
    class out entirely for open-world novelty evaluation) falls back to
    'weighted', matching the existing 3+-class behavior - sklearn's
    average='binary' has no meaningful pos_label for non-{0,1} labels and
    raises rather than picking one arbitrarily.

    Args:
        y: Array of class labels.

    Returns:
        'binary' if the unique label set is exactly a subset of {0, 1}, else 'weighted'.
    """
    unique_labels = set(np.unique(y).tolist())
    return 'binary' if unique_labels <= {0, 1} else 'weighted'


def load_conformal_config(path: Path = Path(__file__).parent / 'conformal_config.toml') -> dict:
    """
    Load conformal evaluator configuration from TOML file.

    Args:
        path (Path): Path to the TOML config file.

    Returns:
        dict[str, Any]: Dictionary of loaded configuration parameters.
    """
    if not path.exists():
        raise FileNotFoundError(f'Missing TOML config at {path}')

    return toml.load(path)


if __name__ == '__main__':
    raise NotImplementedError('This module is not intended to be run directly. ')
