# firce.conformalEval.conformal_evaluators
"""
Unified Conformal Evaluation Interface

This module provides a wrapper (`ConformalEvaluator`) and a factory (`ConformalEvaluatorFactory`)
to support interchangeable usage of various conformal evaluation strategies for
drift detection in machine learning pipelines.

Supported CE Backends:
- Inductive Conformal Evaluation (ICE)
- Cross Conformal Evaluation (CCE)
- Approximate Transductive Conformal Evaluation (Approx-TCE)

Key Capabilities:
- Instantiate appropriate CE implementation via a factory pattern.
- Calibrate CE models on labeled data with confidence thresholds.
- Detect distribution drift based on p-value thresholds.
- Handle diverse p-value output formats robustly (scalar, array, dict, DataFrame).

This abstraction simplifies downstream CE integration and enables dynamic evaluator
selection with consistent calibration and drift detection APIs.
"""

import logging
import time

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from firce.conformalEval.adaptive_sig_ctlr import AdaptiveSignificanceController
from firce.conformalEval.approx_cce import ApproxCrossConformalEvaluator as _ApproxCCEImpl
from firce.conformalEval.cce import CrossConformalEvaluator as _CCEImpl
from firce.conformalEval.ice import InductiveConformalEvaluator as _ICEImpl
from firce.conformalEval.tce import ApproximateTransductiveConformalEvaluator as _ApproxTCEImpl
from firce.utils.config import CEType
from firce.utils.perf_stats import PerformanceStats

logger = logging.getLogger(__name__)


class ConformalEvaluatorFactory:
    """
    Factory class for creating conformal evaluator instances.

    Supports dynamic instantiation of Inductive, Cross, and Approximate Transductive
    conformal evaluation strategies based on the specified evaluator type.
    """

    @staticmethod
    def create(
        evaluator_type: CEType,
        model: str,
        significance_controller: Optional[AdaptiveSignificanceController] = None,
        **kwargs,
    ) -> _ICEImpl | _CCEImpl | _ApproxTCEImpl | _ApproxCCEImpl:
        """
        Instantiate the appropriate conformal evaluator based on type.

        Args:
            evaluator_type (str): One of 'ice', 'cce', or 'approx_tce'.
            model (Any): Trained ML model to wrap in conformal evaluation.
            **kwargs: Additional keyword arguments passed to the evaluator.

        Returns:
            Any: Instance of the selected conformal evaluator.
        """
        if evaluator_type == CEType.ICE:
            return _ICEImpl(model=model, significance_controller=significance_controller, **kwargs)
        elif evaluator_type == CEType.CCE:
            return _CCEImpl(model=model, significance_controller=significance_controller, **kwargs)
        elif evaluator_type == CEType.APPROX_TCE:
            return _ApproxTCEImpl(model=model, significance_controller=significance_controller, **kwargs)
        elif evaluator_type == CEType.APPROX_CCE:
            return _ApproxCCEImpl(model=model, significance_controller=significance_controller, **kwargs)
        else:
            raise ValueError(f'Unknown evaluator type: {evaluator_type}')


def _normalize_p_values(raw: Any, default_cls: Any) -> tuple:
    """
    Reduce any supported ``predict_p_values`` return shape to a ``(classes, p_values)`` pair of 1-element arrays.

    Supported shapes: structured dict with 'class'/'p_value', one-row DataFrame, 1-D array, scalar.
    Shapes without a class (1-D array, scalar) are attributed to ``default_cls``.

    Raises:
        ValueError: If the shape is not supported.
    """
    if isinstance(raw, dict) and 'class' in raw and 'p_value' in raw:
        cls, pval = raw['class'][0], raw['p_value'][0]
    elif isinstance(raw, pd.DataFrame):
        cls, pval = raw.iloc[0]['class'], raw.iloc[0]['p_value']
    elif isinstance(raw, np.ndarray) and raw.ndim == 1:
        cls, pval = default_cls, raw[0]
    elif isinstance(raw, (float, int)):
        cls, pval = default_cls, float(raw)
    else:
        raise ValueError(f'Unexpected p_values format: {type(raw)}')
    return np.array([cls]), np.array([pval])


class ConformalEvaluator:
    """
    Unified wrapper for conformal evaluation using various methods.

    Handles calibration and drift detection using a specified CE strategy
    (ICE, CCE, or Approximate TCE). This abstraction allows switching between
    CE types without changing calling logic elsewhere.
    """

    def __init__(
        self,
        evaluator_type: CEType,
        model: Any,
        significance_controller: Optional[AdaptiveSignificanceController] = None,
        **kwargs,
    ):
        """
        Initialize a ConformalEvaluator with the desired backend strategy.

        Args:
            evaluator_type (str): One of 'ice', 'cce', or 'approx_tce'.
            model (Any): Pretrained classifier to use for conformal evaluation.
            **kwargs: Any other CE-specific keyword arguments.
        """
        self.evaluator = ConformalEvaluatorFactory.create(evaluator_type, model, significance_controller, **kwargs)
        self.thresholds: Optional[Dict[Any, float]] = None
        self.significance_controller = significance_controller

    def calibrate(self, X_train: np.ndarray, y_train: np.ndarray, perf_stats: PerformanceStats, **calib_kwargs):
        """
        Calibrate the underlying CE model on a training set.

        Sets per-class p-value thresholds for later drift detection.

        Args:
            X_train (np.ndarray): Input features of shape (n_samples, n_features).
            y_train (np.ndarray): Corresponding ground truth labels.
            **calib_kwargs: Optional calibration parameters like number of folds.
        """
        logger.info('Starting CE calibration with %d samples...', len(X_train))
        t0 = time.perf_counter()
        self.evaluator.calibrate(X_train, y_train, perf_stats, **calib_kwargs)
        self.thresholds = self.evaluator.get_thresholds()
        elapsed = time.perf_counter() - t0
        logger.info('CE calibration completed in %.4fs', elapsed)
        logger.debug('Extracted thresholds: %s', self.thresholds)

    def detect_drift(self, X: np.ndarray) -> np.ndarray:
        """
        Evaluate a single sample and detect drift based on conformal thresholds.

        Args:
            X (np.ndarray): Input feature matrix of shape (1, n_features).

        Returns:
            np.ndarray: Boolean array of shape (1,) where True indicates drift.

        Raises:
            RuntimeError: If CE has not been calibrated yet.
            ValueError: If the returned p-value format is not supported.
        """
        if self.thresholds is None:
            raise RuntimeError('Conformal evaluator must be calibrated before detection.')
        expected = getattr(self.evaluator.model, 'n_features_in_', None)
        if expected is not None and X.shape[1] != expected:
            logger.debug('Model expects %s features, received %s features.', expected, X.shape[1])
        classes, pvals = _normalize_p_values(self.evaluator.predict_p_values(X), next(iter(self.thresholds)))
        cls, pval = classes[0], pvals[0]
        if self.significance_controller:
            self.significance_controller.update(classes, pvals)
        thresh = self._threshold_for(cls)
        drifted = pval < thresh
        logger.debug('Drift check (class: %s): p-value=%.6f vs threshold=%.6f', cls, pval, thresh)
        if drifted:
            logger.info('Drift detected for class %s', cls)
        return np.array([drifted])

    def _threshold_for(self, cls: Any) -> float:
        """Return the live threshold for ``cls``: controller's when present, else the calibrated one."""
        if self.significance_controller:
            return self.significance_controller.get_thresholds().get(cls, self.thresholds.get(cls))
        return self.thresholds.get(cls)


if __name__ == '__main__':
    raise NotImplementedError('This module is not intended to be run directly. ')
