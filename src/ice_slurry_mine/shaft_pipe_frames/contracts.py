"""Contracts for deep-shaft ice-slurry pipe segment telemetry slicing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


class PipeFrameError(ValueError):
    """Raised when shift window policies or segment readings fail validation."""


@dataclass(frozen=True)
class PipeSegmentReading:
    """Single telemetry reading along an underground ice-slurry transport pipe."""

    reading_id: str
    mine_level_m: int
    tunnel_id: str
    pipe_segment_id: str
    sample_ts: float
    ice_fraction: float
    wall_delta_t_c: float
    mass_flow_kg_s: float
    pressure_drop_kpa: float
    observed_loss_kw: float
    sensor_mask: int = 1
    is_flush_cycle: bool = False
    is_padding: bool = False


@dataclass(frozen=True)
class ShiftWindowPolicy:
    """Causal shift-window bounds and exclusion flags for pipe telemetry."""

    shift_id: str
    window_start_ts: float
    window_cutoff_ts: float
    min_level_m: int = 100
    max_level_m: int = 2000
    exclude_flush_cycles: bool = True
    exclude_padding: bool = True

    def validate(self) -> None:
        if not self.shift_id.strip():
            raise PipeFrameError("shift_id must be non-empty")
        if self.window_cutoff_ts < self.window_start_ts:
            raise PipeFrameError("window_cutoff_ts must be >= window_start_ts")
        if self.max_level_m < self.min_level_m:
            raise PipeFrameError("max_level_m must be >= min_level_m")


@dataclass(frozen=True)
class SliceAudit:
    """Audit breakdown explaining why telemetry records were excluded."""

    total_received: int
    active_count: int
    dropped_future_causal: int = 0
    dropped_before_window: int = 0
    dropped_flush_cycle: int = 0
    dropped_padding_or_mask: int = 0
    dropped_non_finite: int = 0
    dropped_duplicate_id: int = 0
    dropped_out_of_level: int = 0


@dataclass(frozen=True)
class FramedPipeSlice:
    """Canonically ordered, causally filtered slice of active pipe readings."""

    shift_id: str
    window_start_ts: float
    window_cutoff_ts: float
    readings: Tuple[PipeSegmentReading, ...]
    audit: SliceAudit
    tunnel_ids: Tuple[str, ...] = field(default_factory=tuple)
