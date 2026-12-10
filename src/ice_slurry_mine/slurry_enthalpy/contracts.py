"""Contracts for shifted centered enthalpy moment statistics and normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


class EnthalpyError(ValueError):
    """Raised when thermal normalization configuration or inputs are invalid."""


@dataclass(frozen=True)
class ThermalNormalizationConfig:
    """Configuration for guarded moment normalization and thermal scaling."""

    variance_floor: float = 1e-12
    thermal_scale: float = 0.25
    latent_heat_coeff_kj_kg: float = 333.5
    wall_transfer_coeff: float = 0.018

    def validate(self) -> None:
        if self.variance_floor <= 0.0:
            raise EnthalpyError("variance_floor must be positive")
        if self.thermal_scale <= 0.0:
            raise EnthalpyError("thermal_scale must be positive")


@dataclass(frozen=True)
class MomentStats:
    """Shift-safe centered moment statistics supporting exact parallel merging."""

    count: int
    mean: float
    m2: float
    variance: float
    stddev: float
    anchor_shift: float
    is_degenerate: bool
    mean_dec: str = "0"
    m2_dec: str = "0"


@dataclass(frozen=True)
class SegmentEnthalpyRecord:
    """Normalized pipe segment record with standardized features and thermal weight."""

    reading_id: str
    mine_level_m: int
    tunnel_id: str
    pipe_segment_id: str
    z_ice_fraction: float
    z_wall_delta_t: float
    z_mass_flow: float
    thermal_weight: float
    slurry_cooling_capacity_kw: float
    observed_loss_kw: float
    pressure_drop_kpa: float


@dataclass(frozen=True)
class EnthalpyBatchSummary:
    """Aggregated moment profiles and normalized segment records for a pipe slice."""

    shift_id: str
    active_count: int
    ice_moments: MomentStats
    delta_t_moments: MomentStats
    flow_moments: MomentStats
    records: Tuple[SegmentEnthalpyRecord, ...]
    empty_level_guarded: bool
