"""Parity probing across execution topologies, memory linearity, and fault replay."""

from ice_slurry_mine.chill_parity_check.contracts import (
    FaultReplayReport,
    MemoryProbeReport,
    ParitySuiteReport,
    TopologyOutcome,
)
from ice_slurry_mine.chill_parity_check.service import (
    generate_shift_readings,
    run_fault_replay_suite,
    run_memory_linearity_probe,
    run_topology_parity_probe,
)

__all__ = [
    "FaultReplayReport",
    "MemoryProbeReport",
    "ParitySuiteReport",
    "TopologyOutcome",
    "generate_shift_readings",
    "run_fault_replay_suite",
    "run_memory_linearity_probe",
    "run_topology_parity_probe",
]
