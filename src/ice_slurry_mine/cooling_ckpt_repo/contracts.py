"""Contracts for SQLite WAL cooling checkpoint ledger and rollback isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from ice_slurry_mine.blockage_guard.contracts import QuarantinedPipeHold
from ice_slurry_mine.drift_tunnel_sum.contracts import SegmentContribution

SegmentContributionPayload = SegmentContribution


class CoolingCkptError(RuntimeError):
    """Base error for cooling checkpoint ledger operations."""


class EpochConflictError(CoolingCkptError):
    """Raised when optimistic epoch check fails inside BEGIN IMMEDIATE."""


@dataclass(frozen=True)
class BatchCommitCommand:
    """Idempotent commit payload for one shift microbatch or full batch."""

    batch_key: str
    shift_id: str
    expected_epoch: int
    tunnel_id: str
    reading_ids: Tuple[str, ...]
    heat_loss_dec: str
    model_weights: Tuple[float, float, float, float]
    active_count: int
    holds: Tuple[QuarantinedPipeHold, ...] = ()
    capacity_dec: Optional[str] = None
    applied_steps: Optional[int] = None
    contributions: Tuple["SegmentContributionPayload", ...] = ()


@dataclass(frozen=True)
class CommitReceipt:
    """Receipt returned after an atomic or idempotently replayed batch commit."""

    batch_key: str
    shift_id: str
    calibration_epoch: int
    total_heat_loss_dec: str
    active_segment_count: int
    model_weights: Tuple[float, float, float, float]
    idempotent_replay: bool
    holds_recorded: int
    applied_steps: int = 0


@dataclass(frozen=True)
class EpochSnapshot:
    """Read model for a committed shift calibration epoch."""

    shift_id: str
    calibration_epoch: int
    model_weights: Tuple[float, float, float, float]
    total_heat_loss_dec: str
    active_segment_count: int
    status: str
    updated_at: float
    applied_steps: int = 0


@dataclass(frozen=True)
class RetractionReceipt:
    """Result of retracting a previously committed pipe batch."""

    batch_key: str
    shift_id: str
    new_calibration_epoch: int
    recomputed_heat_loss_dec: str
    active_segment_count: int
    already_retracted: bool
    applied_steps: int = 0


@dataclass(frozen=True)
class RollbackReceipt:
    """Result of rolling back a shift checkpoint to an earlier calibration epoch."""

    shift_id: str
    rolled_back_from_epoch: int
    target_epoch: int
    restored_weights: Tuple[float, float, float, float]
    restored_heat_loss_dec: str
    invalidated_batches: int
    invalidated_holds: int
    restored_applied_steps: int = 0
