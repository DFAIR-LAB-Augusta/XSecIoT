from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from firce.conformalEval.conformal_evaluators import ConformalEvaluator
from firce.drift_monitor.base import DriftDetectionResult
from firce.utils.perf_stats import PerformanceStats

if TYPE_CHECKING:
    from firce.conformalEval.adaptive_sig_ctlr import AdaptiveSignificanceController
    from firce.utils.config import CEType


class ConformalDriftMonitor:
    """Adapter that exposes FIRCE CE backends through the DriftMonitor interface."""

    def __init__(
        self,
        ce_type: CEType,
        model: Any,
        significance_controller: AdaptiveSignificanceController | None = None,
        drift_threshold: float = 0.0,
        **ce_kwargs: Any,
    ) -> None:
        self._drift_threshold = drift_threshold
        self._evaluator = ConformalEvaluator(
            ce_type,
            model,
            significance_controller=significance_controller,
            **ce_kwargs,
        )

    @property
    def model(self) -> Any:
        """The underlying calibrated model this monitor's CE evaluator wraps."""
        return self._evaluator.evaluator.model

    @property
    def calibration_scores(self) -> dict:
        """Per-class calibration nonconformity scores, as produced by CE calibration."""
        return self._evaluator.evaluator.calibration_scores

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        perf_stats: PerformanceStats | None = None,
    ) -> None:
        if perf_stats is None:
            perf_stats = PerformanceStats()
        self._evaluator.calibrate(X_train, y_train, perf_stats)

    def detect(self, X: np.ndarray) -> DriftDetectionResult:
        flags = np.asarray(self._evaluator.detect_drift(X), dtype=bool).reshape(-1)
        flagged_fraction = float(flags.mean()) if len(flags) else 0.0
        return DriftDetectionResult(
            row_flags=flags,
            chunk_drift=bool(flags.any()) if self._drift_threshold <= 0.0 else flagged_fraction > self._drift_threshold,
            scores=None,
            metadata={
                'drift_count': int(flags.sum()),
                'chunk_size': int(len(flags)),
                'flagged_fraction': flagged_fraction,
            },
        )
