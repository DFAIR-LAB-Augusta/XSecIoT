from __future__ import annotations

import logging
import warnings

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import f1_score

from firce.runtime.constants import FULL_DROP_COLS, _label_column
from firce.utils.config import ModelType, ModelVariant
from fire.preprocessing import clean_data
from fire.simulations import preprocess_chunk

if TYPE_CHECKING:
    from firce.runtime.sim_types import SimulationRuntime

logger = logging.getLogger(__name__)

Artifacts = tuple[Any, Any, Any, Any]
NOT_EVALUATED = 'not evaluated'


@dataclass
class PendingPromotion:
    """A promotion whose rollback check waits for the next validation slice."""

    predecessor: Artifacts
    promoted: Artifacts
    entry: dict[str, Any]


def split_holdout(df: pd.DataFrame, holdout: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a retrain frame into a fit part and the newest `holdout` fraction.

    Args:
        df: Retrain frame in arrival order.
        holdout: Fraction in (0, 1) of the newest rows to hold out.

    Returns:
        Tuple of the fit frame and the held-out tail; each keeps at least one row when len(df) >= 2.
    """
    n_hold = min(max(1, round(len(df) * holdout)), max(len(df) - 1, 0))
    cut = len(df) - n_hold
    return df.iloc[:cut], df.iloc[cut:]


def install_artifacts(runtime: SimulationRuntime, artifacts: Artifacts) -> None:
    """Install scaler, PCA, model and label encoder on the runtime."""
    runtime.scaler, runtime.pca, runtime.model, runtime.label_encoder = artifacts


def current_artifacts(runtime: SimulationRuntime) -> Artifacts:
    """Return the runtime's scaler, PCA, model and label encoder."""
    return runtime.scaler, runtime.pca, runtime.model, runtime.label_encoder


def apply_guarded_policy(runtime: SimulationRuntime, candidate: Artifacts, df_holdout: pd.DataFrame) -> None:
    """
    Decide whether a retrained candidate replaces the incumbent, and check the last promotion for rollback.

    The held-out tail doubles as the validation slice for the previous promotion: when that promotion scores below
    its predecessor on this slice, the predecessor is restored before the candidate is weighed.

    Args:
        runtime: Mutable simulation runtime.
        candidate: Scaler, PCA, model and label encoder trained on the fit part of the retrain frame.
        df_holdout: Newest slice of the retrain frame, not seen by the candidate.
    """
    _check_rollback(runtime, df_holdout)

    incumbent = current_artifacts(runtime)
    incumbent_f1 = score_macro_f1(runtime, incumbent, df_holdout)
    candidate_f1 = score_macro_f1(runtime, candidate, df_holdout)
    promote = candidate_f1 >= incumbent_f1 + runtime.config.guarded_delta
    entry = {
        'decision': 'promote' if promote else 'defer',
        'candidate_f1': candidate_f1,
        'incumbent_f1': incumbent_f1,
        'delta': runtime.config.guarded_delta,
    }
    if promote:
        entry['rollback'] = NOT_EVALUATED
        install_artifacts(runtime, candidate)
        runtime.guarded_pending = PendingPromotion(predecessor=incumbent, promoted=candidate, entry=entry)
    _record(runtime, entry)


def _check_rollback(runtime: SimulationRuntime, df_holdout: pd.DataFrame) -> None:
    """Score the pending promotion against its predecessor on this slice and restore the predecessor on regression."""
    pending = runtime.guarded_pending
    if pending is None:
        return
    runtime.guarded_pending = None
    promoted_f1 = score_macro_f1(runtime, pending.promoted, df_holdout)
    predecessor_f1 = score_macro_f1(runtime, pending.predecessor, df_holdout)
    rolled_back = promoted_f1 < predecessor_f1
    pending.entry['rollback'] = 'rolled back' if rolled_back else 'kept'
    if rolled_back:
        install_artifacts(runtime, pending.predecessor)
    _record(
        runtime,
        {
            'decision': 'rollback' if rolled_back else 'keep',
            'candidate_f1': promoted_f1,
            'incumbent_f1': predecessor_f1,
        },
    )


def _record(runtime: SimulationRuntime, entry: dict[str, Any]) -> None:
    """Append a decision to the runtime log and emit it."""
    runtime.guarded_log.append(entry)
    logger.info(
        'Guarded maintenance: %s (candidate macro-F1 %.4f, incumbent macro-F1 %.4f, rollback: %s)',
        entry['decision'],
        entry['candidate_f1'],
        entry['incumbent_f1'],
        entry.get('rollback', 'n/a'),
    )


def score_macro_f1(runtime: SimulationRuntime, artifacts: Artifacts, df: pd.DataFrame) -> float:
    """
    Score an artifact set by macro-F1 on a labelled frame.

    Args:
        runtime: Runtime supplying the configuration.
        artifacts: Scaler, PCA, model and label encoder to score.
        df: Labelled frame in the retrain-buffer format.

    Returns:
        Macro-F1 of the predictions against the frame's labels.
    """
    scaler, pca, model, label_encoder = artifacts
    config = runtime.config
    clean_df = clean_data(df, config.is_unsw)
    y_true = clean_df[_label_column(config.model_type)].to_numpy()
    x_df = preprocess_chunk(clean_df, FULL_DROP_COLS).select_dtypes(include=['number'])
    if hasattr(scaler, 'feature_names_in_'):
        x_df = x_df.reindex(columns=list(scaler.feature_names_in_))
        x_df = x_df.fillna(pd.Series(scaler.mean_, index=x_df.columns))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='X does not have valid feature names')
        x_scaled = scaler.transform(x_df)
    x_in = pca.transform(x_scaled) if config.use_pca and pca is not None else x_scaled

    pred = _predict(runtime, model, x_in)
    if config.model_type == ModelType.MULTI and label_encoder is not None:
        pred = label_encoder.inverse_transform(pred.astype(int))
    return float(f1_score(y_true, pred, average='macro', zero_division=0))


def _predict(runtime: SimulationRuntime, model: Any, x: np.ndarray) -> np.ndarray:
    """Predict class ids (or binary labels) for a feature matrix."""
    config = runtime.config
    if config.model_variant == ModelVariant.FEEDFORWARD:
        xt = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(config.device)
        model.eval()
        with torch.no_grad():
            logits = model(xt)
        if config.model_type == ModelType.BINARY:
            return (torch.sigmoid(logits).flatten() > 0.5).cpu().numpy().astype(int)
        return torch.argmax(logits, dim=-1).cpu().numpy()
    if config.model_variant == ModelVariant.XGB and not hasattr(model, 'predict_proba'):
        import xgboost as xgb

        fnames = [f'f_{i}' for i in range(x.shape[1])]
        return np.asarray(model.predict(xgb.DMatrix(x, feature_names=fnames))).astype(int)
    return np.asarray(model.predict(x))
