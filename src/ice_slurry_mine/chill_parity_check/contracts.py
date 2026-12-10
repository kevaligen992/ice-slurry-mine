"""Contracts for topology parity probes, tracemalloc linearity, and fault replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class TopologyOutcome:
    """Numerical output captured from one execution topology."""

    mode: str
    active_count: int
    total_heat_loss_dec: str
    total_heat_loss_kw: float
    weights_after: Tuple[float, float, float, float]
    mean_squared_error: float


@dataclass(frozen=True)
class ParitySuiteReport:
    """Parity verification summary comparing all execution topologies against full pass."""

    shift_id: str
    reference_mode: str
    all_matched: bool
    max_heat_loss_diff: float
    max_weight_diff: float
    outcomes: Dict[str, TopologyOutcome]


@dataclass(frozen=True)
class MemoryProbeReport:
    """Linear memory scaling probe results via stdlib tracemalloc."""

    small_items: int
    large_items: int
    small_peak_kb: float
    large_peak_kb: float
    scale_factor: float
    memory_ratio: float
    is_linear_bounded: bool


@dataclass(frozen=True)
class FaultReplayReport:
    """Structured audit report from replaying concurrency, blockage, and rollback faults."""

    stale_epoch_rejected: bool
    idempotent_replay_verified: bool
    ice_plug_quarantined: bool
    retraction_exact_match: bool
    rollback_isolated_downstream: bool
    all_faults_passed: bool
    details: Dict[str, object]
    concurrent_multishift_isolated: bool = True
    restart_resume_parity: bool = True
    empty_batch_decay_stable: bool = True
