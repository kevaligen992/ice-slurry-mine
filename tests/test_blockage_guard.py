"""Unit tests for blockage_guard ice-plug quarantine, attenuation, and safe pressure weights."""

from __future__ import annotations

import math
import unittest

from ice_slurry_mine.blockage_guard import (
    BlockageGuardArbiter,
    BlockageGuardConfig,
    BlockageGuardError,
    StaleGuardEpochError,
    normalize_pressure_drop_weights,
    robust_median_and_mad,
)
from ice_slurry_mine.shaft_pipe_frames import PipeSegmentReading


def _pipe(
    rid: str,
    pressure: float,
    ice: float = 0.25,
    flow: float = 14.0,
    tunnel: str = "east-drift-01",
) -> PipeSegmentReading:
    return PipeSegmentReading(
        reading_id=rid,
        mine_level_m=1120,
        tunnel_id=tunnel,
        pipe_segment_id=f"seg-{rid}",
        sample_ts=1200.0,
        ice_fraction=ice,
        wall_delta_t_c=42.0,
        mass_flow_kg_s=flow,
        pressure_drop_kpa=pressure,
        observed_loss_kw=22.0,
    )


class TestBlockageGuard(unittest.TestCase):
    def test_extreme_pressure_weights_avoid_overflow_and_underflow(self) -> None:
        extreme_pos = normalize_pressure_drop_weights([1e5, 1e5 + 1.0, 2e5], temperature=10.0)
        self.assertTrue(all(math.isfinite(w) for w in extreme_pos))
        self.assertAlmostEqual(sum(extreme_pos), 1.0, places=12)
        self.assertGreater(extreme_pos[0], extreme_pos[1])
        self.assertEqual(extreme_pos[2], 0.0)

        extreme_neg = normalize_pressure_drop_weights([-1e5, -1e5, 1e5], temperature=10.0)
        self.assertTrue(all(math.isfinite(w) for w in extreme_neg))
        self.assertAlmostEqual(extreme_neg[0], 0.5, places=12)
        self.assertAlmostEqual(extreme_neg[1], 0.5, places=12)
        self.assertEqual(extreme_neg[2], 0.0)

    def test_hard_ice_plug_quarantined_and_attenuated(self) -> None:
        readings = [
            _pipe("r1", 42.0),
            _pipe("r2", 44.0),
            _pipe("r3", 45.0),
            _pipe("r4", 43.0),
            _pipe("plug-hard", 410.0, ice=0.52, flow=3.8, tunnel="deep-bypass-02"),
        ]
        arbiter = BlockageGuardArbiter(calibration_epoch=1)
        res = arbiter.evaluate_readings("shift-1120", readings, calibration_epoch=1)
        self.assertEqual(res.attenuation_by_reading["plug-hard"], 0.0)
        self.assertEqual(res.attenuation_by_reading["r1"], 1.0)
        self.assertEqual(len(res.holds), 1)
        self.assertEqual(res.holds[0].reason, "hard_ice_plug_quarantine")

    def test_soft_pressure_surge_receives_partial_attenuation(self) -> None:
        readings = [
            _pipe("r1", 45.0),
            _pipe("r2", 46.0),
            _pipe("r3", 45.5),
            _pipe("r4", 46.5),
            _pipe("surge", 130.0),
        ]
        cfg = BlockageGuardConfig(hard_pressure_kpa=250.0, mad_z_threshold=4.0, soft_attenuation=0.2)
        arbiter = BlockageGuardArbiter(config=cfg, calibration_epoch=1)
        res = arbiter.evaluate_readings("shift-surge", readings, calibration_epoch=1)
        self.assertEqual(res.attenuation_by_reading["surge"], 0.2)
        self.assertEqual(res.holds[0].reason, "pressure_surge_attenuated")

    def test_stale_epoch_rejected_and_rollback_drops_newer_holds(self) -> None:
        arbiter = BlockageGuardArbiter(calibration_epoch=2)
        with self.assertRaises(StaleGuardEpochError):
            arbiter.evaluate_readings("s", [_pipe("r1", 45.0)], calibration_epoch=1)

        arbiter.evaluate_readings("s", [_pipe("r1", 45.0), _pipe("p2", 380.0)], calibration_epoch=2)
        arbiter.evaluate_readings("s", [_pipe("r1", 45.0), _pipe("p3", 390.0)], calibration_epoch=3)
        self.assertEqual(len(arbiter.active_holds), 2)

        removed = arbiter.rollback_to_epoch(2)
        self.assertEqual(removed, 1)
        self.assertEqual(arbiter.calibration_epoch, 2)
        self.assertEqual(len(arbiter.active_holds), 1)

    def test_robust_median_and_mad_order_invariance(self) -> None:
        vals = [40.0, 42.0, 44.0, 46.0, 350.0]
        m1, mad1 = robust_median_and_mad(vals)
        m2, mad2 = robust_median_and_mad(list(reversed(vals)))
        self.assertEqual((m1, mad1), (m2, mad2))
        self.assertEqual(m1, 44.0)
        self.assertEqual(mad1, 2.0)

    def test_empty_and_invalid_inputs_handled_safely(self) -> None:
        arbiter = BlockageGuardArbiter(calibration_epoch=1)
        empty = arbiter.evaluate_readings("s-empty", [], calibration_epoch=1)
        self.assertEqual(empty.holds, ())
        self.assertEqual(empty.attenuation_by_reading, {})
        with self.assertRaises(BlockageGuardError):
            normalize_pressure_drop_weights([math.nan])
        with self.assertRaises(BlockageGuardError):
            BlockageGuardConfig(soft_attenuation=1.5).validate()


if __name__ == "__main__":
    unittest.main()
