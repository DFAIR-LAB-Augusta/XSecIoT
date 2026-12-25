# src/firce/config
"""Pydantic-based configuration for CE simulation and training.

This module defines enums for model type, model variant, and conformal
evaluation (CE) strategy, and provides a Pydantic v2 `SimulationConfig`
model that validates inputs, supports enum coercion, and offers
JSON-friendly serialization.

Key benefits over plain dataclasses:
- Type and value validation with clear errors.
- Enum coercion from strings (e.g., "binary" → `ModelType.BINARY`).
- Immutability via Pydantic's `frozen` config.
- Easy serialization with `model_dump()` and `model_dump_json()`.
"""

import re

from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Dict, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    computed_field,
    field_validator,
    model_validator,
)

from firce.classes import CANONICAL_CLASSES
from firce.novelty.decision_rules import NOVELTY_RULES


class ModelType(str, Enum):
    """Classification task type."""

    BINARY = 'binary'
    MULTI = 'multi'


class ModelVariant(str, Enum):
    """Model architecture choices."""

    DT = 'dt'
    KNN = 'knn'
    RF = 'rf'
    SVM = 'svm'
    FEEDFORWARD = 'feedforward'
    XGB = 'xgb'


class MonitorType(str, Enum):
    NONE = 'none'
    CE = 'ce'
    CADE = 'cade'


class CEType(str, Enum):
    """Conformal evaluation strategy."""

    CCE = 'cce'
    APPROX_TCE = 'approx_tce'
    ICE = 'ice'
    NONE = 'none'
    APPROX_CCE = 'approx_cce'


class AdaptiveChunkConfig(BaseModel):
    """Configuration for adaptive chunking behavior."""

    model_config = ConfigDict(
        frozen=True,
        extra='forbid',
        validate_default=True,
    )

    init_chunk_size: int = 10
    min_chunk_size: int = 1
    max_chunk_size: int = 1000
    ema_decay: float = 0.9
    cooldown_period: int = 0
    step_size: int = 5

    @field_validator(
        'init_chunk_size',
        'min_chunk_size',
        'max_chunk_size',
        'cooldown_period',
        'step_size',
    )
    @classmethod
    def _non_negative(cls, value: int) -> int:
        """Validate that integer parameters are non-negative."""
        if value < 0:
            raise ValueError('must be non-negative')
        return value

    @field_validator('ema_decay')
    @classmethod
    def _ema_in_unit_interval(cls, value: float) -> float:
        """Validate that `ema_decay` lies within the unit interval."""
        if not (0.0 <= value <= 1.0):
            raise ValueError('ema_decay must be in [0, 1]')
        return value

    @field_validator('max_chunk_size')
    @classmethod
    def _max_ge_min(cls, value: int, info) -> int:
        """Validate that `max_chunk_size` is not smaller than `min_chunk_size`."""
        min_value = info.data.get('min_chunk_size', 1)
        if value < min_value:
            raise ValueError('max_chunk_size must be >= min_chunk_size')
        return value

    @field_validator('init_chunk_size')
    @classmethod
    def _init_between_bounds(cls, value: int, info) -> int:
        """Validate that `init_chunk_size` lies within [min_chunk_size, max_chunk_size]."""
        min_value = info.data.get('min_chunk_size', 1)
        max_value = info.data.get('max_chunk_size', 1000)
        if not (min_value <= value <= max_value):
            raise ValueError('init_chunk_size must be within [min_chunk_size, max_chunk_size]')
        return value


class SimulationConfig(BaseModel):
    """Configuration model for CE simulation and training runs."""

    model_config = ConfigDict(
        frozen=True,
        extra='forbid',
        validate_default=True,
        arbitrary_types_allowed=True,
        populate_by_name=True,
    )

    model_type: ModelType
    model_variant: ModelVariant
    ce_type: CEType
    aggregated_path: Path
    flows_path: Path

    adaptive_chunk_config: AdaptiveChunkConfig = Field(default_factory=AdaptiveChunkConfig)

    ce_kwargs: Dict[str, Any] = Field(default_factory=dict)

    threshold: float = 0.5
    is_unsw: bool = False
    chunk_size: int = 1000
    use_pca: bool = False
    use_ASC: bool = False
    log_path: Path = Path('ce_log.csv.gz')
    max_rows: int = 10000
    use_circular_logger: bool = False
    debug: bool = False
    log_to_file: bool = False
    use_svm: bool = False
    use_mlp: bool = False
    label_column: str | None = None
    held_out: tuple[str, ...] = ()
    use_adaptive_chunking: bool = False
    use_cuml: bool = False
    seed: int = 42
    runNum: int = 0
    pipeline: str = ''
    monitor_type: MonitorType = MonitorType.CE
    monitor_kwargs: Dict[str, Any] = Field(default_factory=dict)

    drift_threshold: float = 0.0

    guarded: bool = False
    guarded_holdout: float = 0.2
    guarded_delta: float = 0.0

    novelty_enabled: bool = False
    novelty_tau: float = 0.6
    novelty_alpha: float = 0.3
    novelty_rule: str = 'combined'
    novelty_selective_mode: str = 'unknown_only'
    novelty_sample_rate: float = 0.1
    novelty_window_size: int = 10
    novelty_explain_method: str = 'shap'
    novelty_llm_backend_type: Optional[str] = None
    novelty_llm_model_path: Optional[str] = None

    device_choice: Any = Field(default=None, alias='device', exclude=True)

    @field_validator('device_choice')
    @classmethod
    def _device_choice_well_formed(cls, value: Any) -> Any:
        """Reject a malformed device at construction; `torch` stays unimported here."""
        if value is None or (type(value).__module__ == 'torch' and type(value).__name__ == 'device'):
            return value
        if isinstance(value, str) and re.fullmatch(r'cpu|mps|cuda(:\d+)?', value):
            return value
        raise ValueError(f"device must be None, a torch.device, or 'cpu', 'mps', 'cuda', 'cuda:<index>'; got {value!r}")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def device(self) -> Annotated[Any, PlainSerializer(str, return_type=str)]:
        """The resolved `torch.device`; the device smoke test runs on first use, once per process, never at construction."""
        from firce.models.torch_device import resolve_device

        return resolve_device(self.device_choice)

    @field_validator('threshold')
    @classmethod
    def _threshold_in_unit_interval(cls, value: float) -> float:
        """Validate that `threshold` lies within the unit interval."""
        if not (0.0 <= value <= 1.0):
            raise ValueError('threshold must be in [0, 1]')
        return value

    @field_validator('drift_threshold')
    @classmethod
    def _drift_threshold_in_half_open_unit_interval(cls, value: float) -> float:
        """Validate that `drift_threshold` (tau_d) lies in [0, 1)."""
        if not (0.0 <= value < 1.0):
            raise ValueError('drift_threshold must be in [0, 1)')
        return value

    @field_validator('guarded_holdout')
    @classmethod
    def _guarded_holdout_in_open_unit_interval(cls, value: float) -> float:
        """Validate that `guarded_holdout` lies in (0, 1)."""
        if not (0.0 < value < 1.0):
            raise ValueError('guarded_holdout must be in (0, 1)')
        return value

    @field_validator('novelty_tau', 'novelty_alpha', 'novelty_sample_rate')
    @classmethod
    def _novelty_float_in_unit_interval(cls, value: float) -> float:
        """Validate that novelty tau/alpha/sample_rate lie within [0, 1]."""
        if not (0.0 <= value <= 1.0):
            raise ValueError('must be in [0, 1]')
        return value

    @field_validator('novelty_rule')
    @classmethod
    def _novelty_rule_is_valid(cls, value: str) -> str:
        """Validate novelty_rule against firce.novelty.decision_rules.NOVELTY_RULES."""
        if value not in NOVELTY_RULES:
            raise ValueError(f'novelty_rule must be one of {NOVELTY_RULES}')
        return value

    @field_validator('novelty_selective_mode')
    @classmethod
    def _novelty_selective_mode_is_valid(cls, value: str) -> str:
        """Validate novelty_selective_mode against firce.novelty.explain's supported modes."""
        valid_modes = ('sampled', 'unknown_only', 'windowed')
        if value not in valid_modes:
            raise ValueError(f'novelty_selective_mode must be one of {valid_modes}')
        return value

    @field_validator('novelty_explain_method')
    @classmethod
    def _novelty_explain_method_is_valid(cls, value: str) -> str:
        """Validate novelty_explain_method against firce.novelty.explain's supported methods."""
        valid_methods = ('shap', 'lime')
        if value not in valid_methods:
            raise ValueError(f'novelty_explain_method must be one of {valid_methods}')
        return value

    @field_validator('held_out')
    @classmethod
    def _held_out_is_canonical(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Validate that every held-out name is a canonical class."""
        unknown = [name for name in value if name not in CANONICAL_CLASSES]
        if unknown:
            raise ValueError(f'held_out contains non-canonical classes: {unknown}')
        return value

    @model_validator(mode='after')
    def _novelty_incompatible_with_cade(self) -> 'SimulationConfig':
        """Reject novelty detection combined with the CADE monitor."""
        if self.novelty_enabled and self.monitor_type == MonitorType.CADE:
            raise ValueError('novelty detection is not supported with the CADE monitor')
        return self

    @field_validator('chunk_size', 'max_rows')
    @classmethod
    def _positive_int(cls, value: int) -> int:
        """Validate that integer sizing parameters are strictly positive."""
        if value <= 0:
            raise ValueError('must be > 0')
        return value

    @field_validator('aggregated_path', 'flows_path')
    @classmethod
    def _file_must_exist(cls, path: Path) -> Path:
        """Validate that provided paths exist and refer to files."""
        if not path.exists():
            raise ValueError(f'path does not exist: {path}')
        if path.is_dir():
            raise ValueError(f'expected a file, got directory: {path}')
        return path

    @field_validator('ce_kwargs')
    @classmethod
    def _validate_ce_kwargs(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        """Validate common CE kwargs if present."""
        folds = params.get('folds', None)
        if folds is not None and int(folds) < 2:
            raise ValueError('ce_kwargs.folds must be >= 2')

        significance = params.get('significance', None)
        if significance is not None and not (0.0 < float(significance) < 1.0):
            raise ValueError('ce_kwargs.significance must be in (0, 1)')

        return params


if __name__ == '__main__':
    raise NotImplementedError('This module is not intended to be run directly.')
