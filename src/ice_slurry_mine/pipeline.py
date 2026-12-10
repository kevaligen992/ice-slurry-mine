"""End-to-end orchestrator tying framing, enthalpy, folding, guard, accumulator, and SQLite WAL."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence

from ice_slurry_mine.blockage_guard.service import BlockageGuardArbiter
from ice_slurry_mine.cooling_ckpt_repo.contracts import BatchCommitCommand
from ice_slurry_mine.cooling_ckpt_repo.service import CoolingCheckpointRepo
from ice_slurry_mine.drift_tunnel_sum.service import (
    DriftTunnelLedger,
    build_contributions,
    fold_tunnel_rollups,
)
from ice_slurry_mine.pump_loss_accum.service import DEFAULT_WEIGHTS, PumpLossAccumulator
from ice_slurry_mine.shaft_pipe_frames.contracts import (
    PipeSegmentReading,
    ShiftWindowPolicy,
)
from ice_slurry_mine.shaft_pipe_frames.service import (
    filter_and_frame_readings,
    parse_reading_dict,
    slice_into_microbatches,
)
from ice_slurry_mine.slurry_enthalpy.service import (
    compute_shifted_moments,
    merge_moment_stats,
    normalize_pipe_slice,
)


class CoolingAlignmentPipeline:
    """Stateful shift-aligned ice-slurry heat-loss estimation and checkpointing service."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._repo = CoolingCheckpointRepo(db_path=db_path)
        self._accumulators: Dict[str, PumpLossAccumulator] = {}
        self._ledgers: Dict[str, DriftTunnelLedger] = {}
        self._guards: Dict[str, BlockageGuardArbiter] = {}

    def close(self) -> None:
        self._repo.close()

    def _ensure_shift_state(
        self, shift_id: str, initial_epoch: int = 1
    ) -> tuple[PumpLossAccumulator, DriftTunnelLedger, BlockageGuardArbiter]:
        if shift_id not in self._accumulators:
            self._accumulators[shift_id] = PumpLossAccumulator(
                initial_weights=DEFAULT_WEIGHTS,
                calibration_epoch=initial_epoch,
            )
            self._ledgers[shift_id] = DriftTunnelLedger(
                shift_id=shift_id,
                calibration_epoch=initial_epoch,
            )
            self._guards[shift_id] = BlockageGuardArbiter(calibration_epoch=initial_epoch)
        return (
            self._accumulators[shift_id],
            self._ledgers[shift_id],
            self._guards[shift_id],
        )

    def commit_shift_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Parse, frame, guard, fold, step, and atomically commit one shift payload."""
        shift_id = str(payload["shift_id"])
        batch_key = str(payload["batch_key"])
        expected_epoch = int(payload.get("expected_epoch", 0))
        micro_size = int(payload.get("microbatch_size", 4))
        window_start = float(payload["window_start_ts"])
        window_cutoff = float(payload["window_cutoff_ts"])

        raw_readings: Sequence[Dict[str, Any]] = payload.get("readings", [])
        parsed: List[PipeSegmentReading] = [parse_reading_dict(item) for item in raw_readings]
        policy = ShiftWindowPolicy(
            shift_id=shift_id,
            window_start_ts=window_start,
            window_cutoff_ts=window_cutoff,
        )
        framed = filter_and_frame_readings(parsed, policy)
        next_epoch = expected_epoch + 1
        accum, ledger, guard = self._ensure_shift_state(shift_id, initial_epoch=next_epoch)

        assessment = guard.evaluate_readings(shift_id, framed.readings, calibration_epoch=next_epoch)
        chunks = slice_into_microbatches(framed, max(1, micro_size)) if framed.readings else []

        if chunks:
            merged_moments = {
                "ice_fraction": merge_moment_stats(
                    [compute_shifted_moments([r.ice_fraction for r in ch.readings]) for ch in chunks]
                ),
                "wall_delta_t_c": merge_moment_stats(
                    [compute_shifted_moments([r.wall_delta_t_c for r in ch.readings]) for ch in chunks]
                ),
                "mass_flow_kg_s": merge_moment_stats(
                    [compute_shifted_moments([r.mass_flow_kg_s for r in ch.readings]) for ch in chunks]
                ),
            }
            batch_contribs = []
            for chunk in chunks:
                summary = normalize_pipe_slice(chunk, reference_moments=merged_moments)
                contribs = build_contributions(summary.records, assessment.attenuation_by_reading)
                batch_contribs.extend(contribs)
                accum.accumulate_microbatch(
                    summary.records,
                    calibration_epoch=next_epoch,
                    attenuation_by_reading=assessment.attenuation_by_reading,
                )
            batch_rollup = fold_tunnel_rollups(shift_id, batch_contribs, calibration_epoch=next_epoch)
            ledger.add_contributions(batch_contribs, calibration_epoch=next_epoch)
        else:
            batch_rollup = fold_tunnel_rollups(shift_id, (), calibration_epoch=next_epoch)

        step = accum.apply_shift_step(shift_id=shift_id, calibration_epoch=next_epoch)
        tunnel_label = (
            framed.tunnel_ids[0]
            if len(framed.tunnel_ids) == 1
            else ("multi" if framed.tunnel_ids else "empty")
        )
        receipt = self._repo.commit_batch(
            BatchCommitCommand(
                batch_key=batch_key,
                shift_id=shift_id,
                expected_epoch=expected_epoch,
                tunnel_id=tunnel_label,
                reading_ids=tuple(r.reading_id for r in framed.readings),
                heat_loss_dec=batch_rollup.total_heat_loss_dec,
                model_weights=step.weights_after,
                active_count=batch_rollup.active_count,
                holds=assessment.holds,
            )
        )
        return {
            "receipt": asdict(receipt),
            "slice_audit": asdict(framed.audit),
            "step": asdict(step),
            "quarantined_holds": [asdict(h) for h in assessment.holds],
        }

    def list_epochs(self, shift_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """List committed and rolled-back calibration epochs."""
        return [asdict(ep) for ep in self._repo.list_epochs(shift_id=shift_id)]

    def retract_batch(self, batch_key: str) -> Dict[str, Any]:
        """Retract a late-invalidated pipe batch and recompute exact shift totals."""
        receipt = self._repo.retract_batch(batch_key)
        return asdict(receipt)

    def rollback_shift(self, shift_id: str, target_epoch: int) -> Dict[str, Any]:
        """Roll back checkpoint ledger and fence downstream accumulator, ledger, and guard."""
        accum = self._accumulators.get(shift_id)
        ledger = self._ledgers.get(shift_id)
        guard = self._guards.get(shift_id)
        receipt = self._repo.rollback_to_epoch(
            shift_id=shift_id,
            target_epoch=target_epoch,
            accumulator=accum,
            ledger=ledger,
            guard=guard,
        )
        return {
            "rollback": asdict(receipt),
            "downstream_epochs": {
                "accumulator": accum.calibration_epoch if accum else None,
                "ledger": ledger.calibration_epoch if ledger else None,
                "guard": guard.calibration_epoch if guard else None,
            },
        }
