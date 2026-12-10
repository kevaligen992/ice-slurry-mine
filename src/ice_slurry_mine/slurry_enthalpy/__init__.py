"""Shifted centered enthalpy moment normalization and thermal-spike safe weighting."""

from ice_slurry_mine.slurry_enthalpy.contracts import (
    EnthalpyBatchSummary,
    EnthalpyError,
    MomentStats,
    SegmentEnthalpyRecord,
    ThermalNormalizationConfig,
)
from ice_slurry_mine.slurry_enthalpy.service import (
    compute_shifted_moments,
    merge_moment_stats,
    normalize_pipe_slice,
    safe_thermal_weights,
    standardize_value,
)

__all__ = [
    "EnthalpyBatchSummary",
    "EnthalpyError",
    "MomentStats",
    "SegmentEnthalpyRecord",
    "ThermalNormalizationConfig",
    "compute_shifted_moments",
    "merge_moment_stats",
    "normalize_pipe_slice",
    "safe_thermal_weights",
    "standardize_value",
]
