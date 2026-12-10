"""Contracts for 30-digit Decimal pairwise tunnel folding and late retraction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Tuple


class DriftSumError(ValueError):
    """Raised on invalid Decimal aggregation inputs or retraction targets."""


@dataclass(frozen=True)
class SegmentContribution:
    """Canonical Decimal contribution for a single active pipe segment reading."""

    reading_id: str
    mine_level_m: int
    tunnel_id: str
    pipe_segment_id: str
    heat_loss_dec: Decimal
    capacity_dec: Decimal
    attenuation_factor: Decimal = Decimal("1")

    def canonical_key(self) -> Tuple[int, str, str, str]:
        return (self.mine_level_m, self.tunnel_id, self.pipe_segment_id, self.reading_id)

    def effective_loss_dec(self) -> Decimal:
        return self.heat_loss_dec * self.attenuation_factor


@dataclass(frozen=True)
class TunnelHeatAggregate:
    """Exact Decimal aggregate for one underground drift tunnel."""

    tunnel_id: str
    active_count: int
    total_heat_loss_dec: str
    total_capacity_dec: str
    mean_heat_loss_kw: float
    reading_ids: Tuple[str, ...]


@dataclass(frozen=True)
class ShiftHeatRollup:
    """Exact shift-level heat-loss rollup across all active mine tunnels."""

    shift_id: str
    calibration_epoch: int
    active_count: int
    total_heat_loss_dec: str
    total_heat_loss_kw: float
    total_capacity_dec: str
    per_tunnel: Dict[str, TunnelHeatAggregate]
    retracted_count: int = 0
