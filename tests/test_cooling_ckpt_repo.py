"""Unit tests for cooling_ckpt_repo SQLite WAL locking, idempotency, retraction, and rollback."""

from __future__ import annotations

from decimal import Decimal
import os
import tempfile
import unittest

from ice_slurry_mine.blockage_guard import BlockageGuardArbiter, QuarantinedPipeHold
from ice_slurry_mine.cooling_ckpt_repo import (
    BatchCommitCommand,
    CoolingCheckpointRepo,
    CoolingCkptError,
    EpochConflictError,
)
from ice_slurry_mine.drift_tunnel_sum import DriftTunnelLedger, build_contributions
from ice_slurry_mine.pump_loss_accum import PumpLossAccumulator
from ice_slurry_mine.shaft_pipe_frames import PipeSegmentReading
from ice_slurry_mine.slurry_enthalpy import SegmentEnthalpyRecord


def _sample_record(rid: str, loss: float = 19.0) -> SegmentEnthalpyRecord:
    return SegmentEnthalpyRecord(
        reading_id=rid,
        mine_level_m=950,
        tunnel_id="east-drift-01",
        pipe_segment_id=f"seg-{rid}",
        z_ice_fraction=0.2,
        z_wall_delta_t=0.3,
        z_mass_flow=-0.1,
        thermal_weight=0.5,
        slurry_cooling_capacity_kw=15.0,
        observed_loss_kw=loss,
        pressure_drop_kpa=45.0,
    )


class TestCoolingCkptRepo(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = CoolingCheckpointRepo(":memory:")

    def tearDown(self) -> None:
        self.repo.close()

    def test_optimistic_epoch_conflict_and_idempotent_replay(self) -> None:
        cmd1 = BatchCommitCommand(
            batch_key="bk-1",
            shift_id="shift-A",
            expected_epoch=0,
            tunnel_id="east-drift-01",
            reading_ids=("r1", "r2"),
            heat_loss_dec="37.50",
            model_weights=(18.1, 1.1, 2.3, -0.7),
            active_count=2,
        )
        r1 = self.repo.commit_batch(cmd1)
        self.assertFalse(r1.idempotent_replay)
        self.assertEqual(r1.calibration_epoch, 1)

        # Idempotent replay with same batch_key must not double-count
        r1_dup = self.repo.commit_batch(cmd1)
        self.assertTrue(r1_dup.idempotent_replay)
        self.assertEqual(r1_dup.calibration_epoch, 1)
        self.assertEqual(Decimal(r1_dup.total_heat_loss_dec), Decimal("37.50"))

        # Stale expected_epoch with new batch_key must raise EpochConflictError
        stale_cmd = BatchCommitCommand(
            batch_key="bk-stale",
            shift_id="shift-A",
            expected_epoch=0,
            tunnel_id="east-drift-01",
            reading_ids=("r3",),
            heat_loss_dec="19.0",
            model_weights=(18.2, 1.1, 2.3, -0.7),
            active_count=1,
        )
        with self.assertRaises(EpochConflictError):
            self.repo.commit_batch(stale_cmd)

    def test_retract_batch_recomputes_exact_decimal_total(self) -> None:
        self.repo.commit_batch(
            BatchCommitCommand(
                batch_key="bk-1",
                shift_id="shift-B",
                expected_epoch=0,
                tunnel_id="east-01",
                reading_ids=("r1",),
                heat_loss_dec="18.123456789012345678",
                model_weights=(18.0, 1.0, 2.0, -0.8),
                active_count=1,
            )
        )
        self.repo.commit_batch(
            BatchCommitCommand(
                batch_key="bk-2",
                shift_id="shift-B",
                expected_epoch=1,
                tunnel_id="west-02",
                reading_ids=("r2",),
                heat_loss_dec="21.876543210987654322",
                model_weights=(18.3, 1.1, 2.1, -0.8),
                active_count=1,
            )
        )
        ret = self.repo.retract_batch("bk-2")
        self.assertFalse(ret.already_retracted)
        self.assertEqual(ret.new_calibration_epoch, 3)
        self.assertEqual(ret.active_segment_count, 1)
        self.assertEqual(Decimal(ret.recomputed_heat_loss_dec), Decimal("18.123456789012345678"))

        # Second retraction of same batch is idempotent
        ret2 = self.repo.retract_batch("bk-2")
        self.assertTrue(ret2.already_retracted)

    def test_rollback_isolates_accumulator_ledger_and_guard(self) -> None:
        acc = PumpLossAccumulator(calibration_epoch=1)
        ledger = DriftTunnelLedger("shift-C", calibration_epoch=1)
        guard = BlockageGuardArbiter(calibration_epoch=1)

        w1 = (18.1, 1.2, 2.4, -0.8)
        hold1 = QuarantinedPipeHold("h1", "shift-C", 1, "r1", "east", "seg-1", "hard_ice_plug_quarantine", 300.0, 0.0)
        hold2 = QuarantinedPipeHold("h2", "shift-C", 2, "r2", "west", "seg-2", "hard_ice_plug_quarantine", 320.0, 0.0)

        self.repo.commit_batch(
            BatchCommitCommand("c-1", "shift-C", 0, "east", ("r1",), "18.5", w1, 1, holds=(hold1,))
        )
        self.repo.commit_batch(
            BatchCommitCommand("c-2", "shift-C", 1, "west", ("r2",), "22.5", (19.0, 1.5, 2.5, -0.5), 1, holds=(hold2,))
        )

        # Populate downstream runtime modules at epoch 2
        acc.accumulate_microbatch([_sample_record("r2")], calibration_epoch=2)
        ledger.add_contributions(build_contributions([_sample_record("r2")]), calibration_epoch=2)
        guard.evaluate_readings(
            "shift-C",
            [PipeSegmentReading("r2", 950, "west", "seg-2", 1100.0, 0.5, 45.0, 4.0, 350.0, 22.5)],
            calibration_epoch=2,
        )
        self.assertEqual(acc.pending_count, 1)

        rb = self.repo.rollback_to_epoch(
            "shift-C", target_epoch=1, accumulator=acc, ledger=ledger, guard=guard
        )
        self.assertEqual(rb.target_epoch, 1)
        self.assertEqual(rb.invalidated_batches, 1)
        self.assertEqual(rb.invalidated_holds, 1)
        self.assertEqual(acc.pending_count, 0)
        self.assertEqual(acc.calibration_epoch, 1)
        self.assertEqual(acc.weights, w1)
        self.assertEqual(ledger.calibration_epoch, 1)
        self.assertEqual(guard.calibration_epoch, 1)
        self.assertEqual(self.repo.count_active_holds("shift-C"), 1)

    def test_wal_file_persistence_and_epoch_listing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = os.path.join(tmp, "mine_ckpt.sqlite3")
            repo = CoolingCheckpointRepo(db_file)
            try:
                repo.commit_batch(
                    BatchCommitCommand("wal-1", "shift-W", 0, "east", ("r1",), "19.25", (18.0, 1.0, 2.0, -0.8), 1)
                )
            finally:
                repo.close()

            reopened = CoolingCheckpointRepo(db_file)
            try:
                epochs = reopened.list_epochs("shift-W")
                self.assertEqual(len(epochs), 1)
                self.assertEqual(Decimal(epochs[0].total_heat_loss_dec), Decimal("19.25"))
            finally:
                reopened.close()

    def test_rollback_to_epoch_zero_restores_defaults(self) -> None:
        self.repo.commit_batch(
            BatchCommitCommand("z-1", "shift-Z", 0, "east", ("r1",), "10.0", (19.0, 1.0, 2.0, -0.8), 1)
        )
        rb = self.repo.rollback_to_epoch("shift-Z", target_epoch=0)
        self.assertEqual(rb.target_epoch, 0)
        self.assertEqual(rb.restored_heat_loss_dec, "0")
        self.assertEqual(rb.invalidated_batches, 1)

    def test_unknown_batch_and_future_rollback_raise(self) -> None:
        with self.assertRaises(CoolingCkptError):
            self.repo.retract_batch("missing-key")
        self.repo.commit_batch(
            BatchCommitCommand("e-1", "shift-E", 0, "east", ("r1",), "10.0", (18.0, 1.0, 2.0, -0.8), 1)
        )
        with self.assertRaises(EpochConflictError):
            self.repo.rollback_to_epoch("shift-E", target_epoch=5)


if __name__ == "__main__":
    unittest.main()
