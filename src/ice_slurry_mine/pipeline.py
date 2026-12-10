"""End-to-end orchestrator tying framing, enthalpy, folding, guard, accumulator, and SQLite WAL.

Isolation and restart model
---------------------------
* Every ``shift_id`` owns an independent runtime bundle (accumulator, ledger,
  guard) guarded by its own re-entrant lock.  Different shifts therefore commit
  concurrently without sharing mutable state; only the SQLite ledger write step
  is serialised (by WAL + ``busy_timeout``), keeping cross-shift coordination
  minimal.
* Commits are *staged then published*: all runtime mutation happens on cloned
  objects, the ledger transaction commits first, and only then is the committed
  bundle adopted.  A failed or fenced commit leaves the live bundle untouched.
* On first use of a shift the bundle is rehydrated from the latest committed
  epoch (weights, applied decay steps, and prior contributions), so a restart
  resumes the exact same inverse-time decay rhythm instead of resetting to
  step 0.  If the process was interrupted after a successful ledger commit but
  before in-memory adoption, the clone catches up to the ledger head first.
"""

from __future__ import annotations

from dataclasses import asdict
import threading
from typing import Any, Dict, List, Optional, Sequence

from ice_slurry_mine.blockage_guard.service import BlockageGuardArbiter
from ice_slurry_mine.cooling_ckpt_repo.contracts import BatchCommitCommand, EpochConflictError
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


class _ShiftBundle:
    """Mutable runtime state for one shift, isolated behind a dedicated lock."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.accumulator: Optional[PumpLossAccumulator] = None
        self.ledger: Optional[DriftTunnelLedger] = None
        self.guard: Optional[BlockageGuardArbiter] = None
        self.initialized = False


class CoolingAlignmentPipeline:
    """Stateful shift-aligned ice-slurry heat-loss estimation and checkpointing service."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._repo = CoolingCheckpointRepo(db_path=db_path)
        self._bundles: Dict[str, _ShiftBundle] = {}
        self._registry_lock = threading.Lock()

    def close(self) -> None:
        self._repo.close()

    # ------------------------------------------------------------------
    # Runtime bundle lifecycle
    # ------------------------------------------------------------------
    def _bundle(self, shift_id: str) -> _ShiftBundle:
        with self._registry_lock:
            bundle = self._bundles.get(shift_id)
            if bundle is None:
                bundle = _ShiftBundle()
                self._bundles[shift_id] = bundle
            return bundle

    def _hydrate(
        self,
        shift_id: str,
        accumulator: PumpLossAccumulator,
        ledger: DriftTunnelLedger,
    ) -> None:
        """Rebuild runtime state from the committed ledger head (restart resume)."""
        head = self._repo.active_head(shift_id)
        if head is None:
            return
        accumulator.rollback_to_epoch(
            head.calibration_epoch,
            head.model_weights,
            restored_step_index=head.applied_steps,
        )
        ledger.rollback_to_epoch(
            head.calibration_epoch,
            retained_contributions=self._repo.active_contributions(shift_id),
        )

    def _ensure_bundle(
        self, shift_id: str, initial_epoch: int = 1
    ) -> _ShiftBundle:
        bundle = self._bundle(shift_id)
        if bundle.initialized:
            return bundle
        with bundle.lock:
            if bundle.initialized:
                return bundle
            accumulator = PumpLossAccumulator(
                initial_weights=DEFAULT_WEIGHTS,
                calibration_epoch=initial_epoch,
            )
            ledger = DriftTunnelLedger(shift_id=shift_id, calibration_epoch=initial_epoch)
            guard = BlockageGuardArbiter(calibration_epoch=initial_epoch)
            self._hydrate(shift_id, accumulator, ledger)
            head = self._repo.active_head(shift_id)
            if head is not None:
                guard.restore_holds(
                    self._repo.active_holds(shift_id),
                    calibration_epoch=head.calibration_epoch,
                )
            bundle.accumulator = accumulator
            bundle.ledger = ledger
            bundle.guard = guard
            bundle.initialized = True
            return bundle

    def _staged_clone(self, bundle: _ShiftBundle) -> tuple[PumpLossAccumulator, DriftTunnelLedger]:
        """Clone the committed runtime state so a failed commit cannot mutate it."""
        assert bundle.accumulator is not None and bundle.ledger is not None
        accum = bundle.accumulator.clone()
        ledger = bundle.ledger.clone()
        return accum, ledger

    def _sync_to_ledger_head(
        self,
        shift_id: str,
        accum: PumpLossAccumulator,
        ledger: DriftTunnelLedger,
    ) -> bool:
        """Advance staged clones to the committed head before applying a new batch.

        Returns True when the clone was moved forward (i.e. the previous in-memory
        publish did not happen, typically after a crash mid-commit).
        """
        head = self._repo.active_head(shift_id)
        if head is None:
            return False
        if accum.calibration_epoch >= head.calibration_epoch:
            return False
        reference = (head.calibration_epoch, head.model_weights, head.applied_steps)
        accum.rollback_to_epoch(*reference)
        ledger.rollback_to_epoch(
            head.calibration_epoch,
            retained_contributions=self._repo.active_contributions(shift_id),
        )
        return True

    # ------------------------------------------------------------------
    # Commit path
    # ------------------------------------------------------------------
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

        bundle = self._ensure_bundle(shift_id, initial_epoch=next_epoch)
        with bundle.lock:
            assert bundle.accumulator is not None and bundle.ledger is not None
            # Reject a stale/duplicate epoch up front so callers consistently see
            # EpochConflictError (HTTP 409) rather than an internal fence error.
            if not self._repo.batch_exists(batch_key):
                head = self._repo.active_head(shift_id)
                ledger_epoch = head.calibration_epoch if head is not None else 0
                if expected_epoch != ledger_epoch:
                    raise EpochConflictError(
                        f"Optimistic lock mismatch for {shift_id}: "
                        f"expected epoch {expected_epoch}, active is {ledger_epoch}"
                    )
            accum, ledger = self._staged_clone(bundle)
            self._sync_to_ledger_head(shift_id, accum, ledger)

            guard = BlockageGuardArbiter(calibration_epoch=next_epoch)
            if bundle.guard is not None:
                # Carry prior quarantine history into the staged arbiter, then
                # discard anything minted beyond the still-committed epoch.
                guard.restore_holds(bundle.guard.active_holds, calibration_epoch=next_epoch)
            assessment = guard.evaluate_readings(
                shift_id, framed.readings, calibration_epoch=next_epoch
            )
            chunks = slice_into_microbatches(framed, max(1, micro_size)) if framed.readings else []

            capacity_total = 0.0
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
                    capacity_total += sum(r.slurry_cooling_capacity_kw for r in summary.records)
                    accum.accumulate_microbatch(
                        summary.records,
                        calibration_epoch=next_epoch,
                        attenuation_by_reading=assessment.attenuation_by_reading,
                    )
                batch_rollup = fold_tunnel_rollups(shift_id, batch_contribs, calibration_epoch=next_epoch)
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
                    capacity_dec=repr(capacity_total),
                    applied_steps=step.step_index,
                    contributions=tuple(batch_contribs) if chunks else (),
                )
            )
            if not receipt.idempotent_replay and chunks:
                ledger.add_contributions(batch_contribs, calibration_epoch=next_epoch)
            # Publish the committed state only after the ledger transaction succeeded.
            if not receipt.idempotent_replay:
                bundle.accumulator.adopt(accum)
                bundle.ledger.adopt(ledger)
                bundle.guard = guard
            return {
                "receipt": asdict(receipt),
                "slice_audit": asdict(framed.audit),
                "step": asdict(step),
                "quarantined_holds": [asdict(h) for h in assessment.holds],
            }

    # ------------------------------------------------------------------
    # Read/retract/rollback paths
    # ------------------------------------------------------------------
    def list_epochs(self, shift_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """List committed and rolled-back calibration epochs."""
        return [asdict(ep) for ep in self._repo.list_epochs(shift_id=shift_id)]

    def retract_batch(self, batch_key: str) -> Dict[str, Any]:
        """Retract a late-invalidated pipe batch and recompute exact shift totals."""
        receipt = self._repo.retract_batch(batch_key)
        bundle = self._bundles.get(receipt.shift_id)
        if bundle is not None:
            with bundle.lock:
                if bundle.accumulator is not None and bundle.ledger is not None:
                    self._sync_to_ledger_head(receipt.shift_id, bundle.accumulator, bundle.ledger)
                    bundle.accumulator.rollback_to_epoch(
                        receipt.new_calibration_epoch,
                        bundle.accumulator.weights,
                        restored_step_index=receipt.applied_steps,
                    )
        return asdict(receipt)

    def rollback_shift(self, shift_id: str, target_epoch: int) -> Dict[str, Any]:
        """Roll back checkpoint ledger and fence downstream accumulator, ledger, and guard."""
        bundle = self._bundles.get(shift_id)
        if bundle is None:
            receipt = self._repo.rollback_to_epoch(shift_id=shift_id, target_epoch=target_epoch)
            return {
                "rollback": asdict(receipt),
                "downstream_epochs": {"accumulator": None, "ledger": None, "guard": None},
            }
        with bundle.lock:
            receipt = self._repo.rollback_to_epoch(
                shift_id=shift_id,
                target_epoch=target_epoch,
                accumulator=bundle.accumulator,
                ledger=bundle.ledger,
                guard=bundle.guard,
            )
            # Rebuild ledger contents from surviving batches at the restored epoch.
            if bundle.ledger is not None:
                bundle.ledger.rollback_to_epoch(
                    target_epoch,
                    retained_contributions=self._repo.active_contributions(shift_id),
                )
            return {
                "rollback": asdict(receipt),
                "downstream_epochs": {
                    "accumulator": bundle.accumulator.calibration_epoch if bundle.accumulator else None,
                    "ledger": bundle.ledger.calibration_epoch if bundle.ledger else None,
                    "guard": bundle.guard.calibration_epoch if bundle.guard else None,
                },
            }
