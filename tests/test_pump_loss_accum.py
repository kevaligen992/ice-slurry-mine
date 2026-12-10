"""Unit tests for pump_loss_accum microbatch gradient parity, clipping, and fencing."""

from __future__ import annotations

from decimal import Decimal
import unittest

from ice_slurry_mine.pump_loss_accum import (
    AccumulatorConfig,
    PumpLossAccumError,
    PumpLossAccumulator,
    StaleEpochError,
    clip_l2_vector,
    predict_segment_loss,
    scheduled_learning_rate,
)
from ice_slurry_mine.slurry_enthalpy import SegmentEnthalpyRecord


def _rec(rid: str, z_ice: float, z_dt: float, z_flow: float, obs: float) -> SegmentEnthalpyRecord:
    return SegmentEnthalpyRecord(
        reading_id=rid,
        mine_level_m=950,
        tunnel_id="east-drift-01",
        pipe_segment_id=f"seg-{rid}",
        z_ice_fraction=z_ice,
        z_wall_delta_t=z_dt,
        z_mass_flow=z_flow,
        thermal_weight=0.25,
        slurry_cooling_capacity_kw=14.0,
        observed_loss_kw=obs,
        pressure_drop_kpa=45.0,
    )


class TestPumpLossAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            _rec("r1", -1.1, -0.8, 0.5, 16.2),
            _rec("r2", -0.3, 0.1, -0.2, 18.7),
            _rec("r3", 0.6, 0.9, -0.7, 21.4),
            _rec("r4", 0.8, -0.2, 0.4, 19.3),
            _rec("r5", 1.2, 1.4, -1.1, 24.8),
        ]

    def test_microbatch_and_full_step_exact_weight_parity_with_norm_clip(self) -> None:
        # Tight max_grad_norm triggers clipping; parity holds because clipping is at shift boundary.
        cfg = AccumulatorConfig(base_lr=0.05, decay_rate=0.1, max_grad_norm=1.5, l2_reg=1e-3)
        full_acc = PumpLossAccumulator(config=cfg, calibration_epoch=1)
        full_acc.accumulate_microbatch(self.records, calibration_epoch=1)
        full_step = full_acc.apply_shift_step("shift-1", calibration_epoch=1)
        self.assertTrue(full_step.was_clipped)

        micro_acc = PumpLossAccumulator(config=cfg, calibration_epoch=1)
        for item in reversed(self.records):
            micro_acc.accumulate_microbatch([item], calibration_epoch=1)
        micro_step = micro_acc.apply_shift_step("shift-1", calibration_epoch=1)

        self.assertEqual(full_step.weights_after, micro_step.weights_after)
        self.assertAlmostEqual(full_step.raw_grad_norm, micro_step.raw_grad_norm, places=12)
        self.assertAlmostEqual(full_step.mean_squared_error, micro_step.mean_squared_error, places=12)

    def test_stale_calibration_epoch_rejected(self) -> None:
        acc = PumpLossAccumulator(calibration_epoch=3)
        with self.assertRaises(StaleEpochError):
            acc.accumulate_microbatch(self.records[:2], calibration_epoch=2)
        with self.assertRaises(StaleEpochError):
            acc.apply_shift_step("shift-stale", calibration_epoch=2)

    def test_decay_schedule_monotonically_decreases(self) -> None:
        lr0 = scheduled_learning_rate(0.1, 0.25, 0)
        lr1 = scheduled_learning_rate(0.1, 0.25, 1)
        lr2 = scheduled_learning_rate(0.1, 0.25, 2)
        self.assertAlmostEqual(lr0, 0.1, places=12)
        self.assertLess(lr1, lr0)
        self.assertLess(lr2, lr1)

    def test_l2_clip_preserves_small_vectors_and_caps_large_vectors(self) -> None:
        small, raw_s, clipped_s, flag_s = clip_l2_vector([Decimal("0.3"), Decimal("0.4")], 2.0)
        self.assertFalse(flag_s)
        self.assertAlmostEqual(raw_s, 0.5, places=12)
        self.assertAlmostEqual(clipped_s, 0.5, places=12)
        self.assertEqual(small, (Decimal("0.3"), Decimal("0.4")))

        large, raw_l, clipped_l, flag_l = clip_l2_vector([Decimal("6"), Decimal("8")], 5.0)
        self.assertTrue(flag_l)
        self.assertAlmostEqual(raw_l, 10.0, places=12)
        self.assertAlmostEqual(clipped_l, 5.0, places=12)
        self.assertAlmostEqual(float(large[0]), 3.0, places=12)
        self.assertAlmostEqual(float(large[1]), 4.0, places=12)

    def test_rollback_clears_pending_gradients_and_restores_weights(self) -> None:
        acc = PumpLossAccumulator(calibration_epoch=1)
        initial = acc.weights
        acc.accumulate_microbatch(self.records[:3], calibration_epoch=1)
        step1 = acc.apply_shift_step("s1", calibration_epoch=1)
        acc.accumulate_microbatch(self.records[3:], calibration_epoch=2)
        self.assertEqual(acc.pending_count, 2)

        acc.rollback_to_epoch(target_epoch=1, restored_weights=step1.weights_after, restored_step_index=1)
        self.assertEqual(acc.pending_count, 0)
        self.assertEqual(acc.calibration_epoch, 1)
        self.assertEqual(acc.weights, step1.weights_after)
        self.assertNotEqual(acc.weights, initial)

    def test_prediction_and_config_validation(self) -> None:
        pred = predict_segment_loss(self.records[0], (18.0, 1.0, 2.0, -1.0))
        expected = 18.0 + 1.0 * (-1.1) + 2.0 * (-0.8) + (-1.0) * 0.5
        self.assertAlmostEqual(pred, expected, places=12)
        with self.assertRaises(PumpLossAccumError):
            AccumulatorConfig(base_lr=0.0).validate()


if __name__ == "__main__":
    unittest.main()
