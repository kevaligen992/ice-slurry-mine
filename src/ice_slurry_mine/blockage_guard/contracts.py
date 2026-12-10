"""Contracts for ice-plug blockage quarantine and extreme pressure weighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


class BlockageGuardError(ValueError):
    """Base error for invalid blockage guard configuration or telemetry inputs."""


class StaleGuardEpochError(BlockageGuardError):
    """Raised when blockage evaluation receives an outdated calibration epoch."""


@dataclass(frozen=True)
class BlockageGuardConfig:
    """Thresholds for ice-plug quarantine and outlier tunnel attenuation."""

    hard_pressure_kpa: float = 220.0
    mad_z_threshold: float = 4.5
    max_ice_fraction_plug: float = 0.45
    min_flow_plug_kg_s: float = 6.0
    soft_attenuation: float = 0.15
    pressure_weight_temp: float = 25.0

    def validate(self) -> None:
        if self.hard_pressure_kpa <= 0.0:
            raise BlockageGuardError("hard_pressure_kpa must be positive")
        if self.mad_z_threshold <= 0.0:
            raise BlockageGuardError("mad_z_threshold must be positive")
        if not (0.0 <= self.soft_attenuation <= 1.0):
            raise BlockageGuardError("soft_attenuation must be in [0, 1]")
        if self.pressure_weight_temp <= 0.0:
            raise BlockageGuardError("pressure_weight_temp must be positive")


@dataclass(frozen=True)
class QuarantinedPipeHold:
    """Quarantine or attenuation record for a blocked or anomalous pipe segment."""

    hold_id: str
    shift_id: str
    calibration_epoch: int
    reading_id: str
    tunnel_id: str
    pipe_segment_id: str
    reason: str
    pressure_drop_kpa: float
    attenuation_factor: float


@dataclass(frozen=True)
class BlockageAssessment:
    """Evaluation output mapping active segments to attenuation factors and holds."""

    shift_id: str
    calibration_epoch: int
    attenuation_by_reading: Dict[str, float]
    pressure_weights_by_reading: Dict[str, float]
    holds: Tuple[QuarantinedPipeHold, ...]
    median_pressure_kpa: float
    mad_pressure_kpa: float
