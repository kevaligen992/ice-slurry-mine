"""Contracts for cooling-loss microbatch gradient accumulation and epoch fencing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


class PumpLossAccumError(ValueError):
    """Base error for invalid accumulator configuration or weight vectors."""


class StaleEpochError(PumpLossAccumError):
    """Raised when a microbatch commit carries an outdated calibration epoch."""


@dataclass(frozen=True)
class AccumulatorConfig:
    """Hyperparameters for cooling-loss ridge gradient accumulation."""

    base_lr: float = 0.05
    decay_rate: float = 0.15
    max_grad_norm: float = 10.0
    l2_reg: float = 1e-4

    def validate(self) -> None:
        if self.base_lr <= 0.0:
            raise PumpLossAccumError("base_lr must be positive")
        if self.decay_rate < 0.0:
            raise PumpLossAccumError("decay_rate must be non-negative")
        if self.max_grad_norm <= 0.0:
            raise PumpLossAccumError("max_grad_norm must be positive")
        if self.l2_reg < 0.0:
            raise PumpLossAccumError("l2_reg must be non-negative")


@dataclass(frozen=True)
class GradientSample:
    """Canonical per-segment gradient contribution before shift-level reduction."""

    reading_id: str
    canonical_key: Tuple[int, str, str, str]
    grad_dec: Tuple[str, str, str, str]
    squared_error_dec: str
    attenuation_weight: float = 1.0


@dataclass(frozen=True)
class ShiftStepReceipt:
    """Result of applying one shift-level gradient step across accumulated microbatches."""

    shift_id: str
    calibration_epoch: int
    step_index: int
    sample_count: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    mean_squared_error: float
    weights_before: Tuple[float, float, float, float]
    weights_after: Tuple[float, float, float, float]
