"""Unit tests for drift_tunnel_sum 30-digit Decimal folding and late retraction."""

from __future__ import annotations

from decimal import Decimal
import random
import unittest

from ice_slurry_mine.drift_tunnel_sum import (
    DriftSumError,
    DriftTunnelLedger,
    build_contributions,
    fold_tunnel_rollups,
    pairwise_decimal_sum,
    retract_contributions,
)
from ice_slurry_mine.slurry_enthalpy import SegmentEnthalpyRecord


def _rec(rid: str, tunnel: str, loss: float, level: int = 950) -> SegmentEnthalpyRecord:
    return SegmentEnthalpyRecord(
        reading_id=rid,
        mine_level_m=level,
        tunnel_id=tunnel,
        pipe_segment_id=f"seg-{rid}",
        z_ice_fraction=0.1,
        z_wall_delta_t=0.2,
        z_mass_flow=-0.1,
        thermal_weight=0.25,
        slurry_cooling_capacity_kw=12.5,
        observed_loss_kw=loss,
        pressure_drop_kpa=45.0,
    )


class TestDriftTunnelSum(unittest.TestCase):
    def test_order_and_partition_invariance_across_tunnels(self) -> None:
        records = [
            _rec("r1", "east-01", 18.6234567890123),
            _rec("r2", "east-01", 19.1511111111111),
            _rec("r3", "west-02", 17.9499999999999),
            _rec("r4", "west-02", 18.8800000000002),
            _rec("r5", "north-03", 20.1144444444444),
            _rec("r6", "north-03", 19.5277777777777),
        ]
        contribs = build_contributions(records)
        ref = fold_tunnel_rollups("shift-A", contribs)

        shuffled = list(records)
        random.Random(123).shuffle(shuffled)
        shuf_rollup = fold_tunnel_rollups("shift-A", build_contributions(shuffled))
        self.assertEqual(ref.total_heat_loss_dec, shuf_rollup.total_heat_loss_dec)
        self.assertEqual(ref.total_capacity_dec, shuf_rollup.total_capacity_dec)

        # Incremental single-item commits via DriftTunnelLedger must match full fold exactly
        ledger = DriftTunnelLedger("shift-A", calibration_epoch=1)
        for item in build_contributions(shuffled):
            ledger.add_contributions([item], calibration_epoch=1)
        inc = ledger.snapshot()
        self.assertEqual(inc.total_heat_loss_dec, ref.total_heat_loss_dec)

    def test_exact_late_pipe_retraction_zero_residual_drift(self) -> None:
        records = [
            _rec("r1", "east-01", 1e12 + 0.1),
            _rec("r2", "east-01", 0.2),
            _rec("r3", "west-02", -1e12),
            _rec("r4", "west-02", 0.3),
        ]
        contribs = build_contributions(records)
        kept, removed = retract_contributions(contribs, ["r1", "r3"])
        self.assertEqual(removed, 2)
        rollup = fold_tunnel_rollups("shift-retract", kept)
        self.assertEqual(Decimal(rollup.total_heat_loss_dec), Decimal("0.5"))

    def test_ledger_retraction_ignores_subsequent_replay_of_retracted_id(self) -> None:
        r1 = _rec("r1", "east-01", 10.25)
        r2 = _rec("r2", "west-02", 20.75)
        c1, c2 = build_contributions([r1, r2])
        ledger = DriftTunnelLedger("shift-L", calibration_epoch=1)
        ledger.add_contributions([c1, c2], calibration_epoch=1)
        snap = ledger.retract_readings(["r2"])
        self.assertEqual(Decimal(snap.total_heat_loss_dec), Decimal("10.25"))
        self.assertEqual(snap.retracted_count, 1)
        # Late arrival of already-retracted reading must not resurrect it
        snap2 = ledger.add_contributions([c2], calibration_epoch=1)
        self.assertEqual(Decimal(snap2.total_heat_loss_dec), Decimal("10.25"))

    def test_attenuation_factor_scales_contribution_in_decimal(self) -> None:
        records = [_rec("r1", "east-01", 20.0), _rec("r2", "east-01", 100.0)]
        contribs = build_contributions(records, attenuation_by_reading={"r2": 0.0})
        rollup = fold_tunnel_rollups("shift-att", contribs)
        self.assertEqual(Decimal(rollup.total_heat_loss_dec), Decimal("20.0"))

    def test_pairwise_decimal_sum_handles_empty_and_cancellation(self) -> None:
        self.assertEqual(pairwise_decimal_sum([]), Decimal("0"))
        vals = [Decimal("1e14"), Decimal("0.123456789012345"), Decimal("-1e14")]
        self.assertEqual(pairwise_decimal_sum(vals), Decimal("0.123456789012345"))

    def test_ledger_rollback_and_stale_epoch_errors(self) -> None:
        ledger = DriftTunnelLedger("shift-rb", calibration_epoch=2)
        c1 = build_contributions([_rec("r1", "east-01", 15.0)])
        with self.assertRaises(DriftSumError):
            ledger.add_contributions(c1, calibration_epoch=1)
        ledger.add_contributions(c1, calibration_epoch=2)
        rolled = ledger.rollback_to_epoch(1)
        self.assertEqual(rolled.calibration_epoch, 1)
        self.assertEqual(rolled.active_count, 0)
        self.assertEqual(Decimal(rolled.total_heat_loss_dec), Decimal("0"))


if __name__ == "__main__":
    unittest.main()
