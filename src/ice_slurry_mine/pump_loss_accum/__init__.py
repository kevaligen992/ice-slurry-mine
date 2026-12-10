"""Microbatch cooling-loss gradient accumulator with norm capping and epoch fencing."""

from ice_slurry_mine.pump_loss_accum.contracts import (
    AccumulatorConfig,
    GradientSample,
    PumpLossAccumError,
    ShiftStepReceipt,
    StaleEpochError,
)
from ice_slurry_mine.pump_loss_accum.service import (
    PumpLossAccumulator,
    clip_l2_vector,
    compute_segment_gradient,
    predict_segment_loss,
    scheduled_learning_rate,
)

__all__ = [
    "AccumulatorConfig",
    "GradientSample",
    "PumpLossAccumError",
    "PumpLossAccumulator",
    "ShiftStepReceipt",
    "StaleEpochError",
    "clip_l2_vector",
    "compute_segment_gradient",
    "predict_segment_loss",
    "scheduled_learning_rate",
]
