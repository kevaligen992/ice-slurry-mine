"""Unit tests for chill_parity_check topology parity, memory linearity, and fault replay."""

from __future__ import annotations

import unittest

from ice_slurry_mine.chill_parity_check import (
    generate_shift_readings,
    run_fault_replay_suite,
    run_memory_linearity_probe,
    run_topology_parity_probe,
)


class TestChillParityCheck(unittest.TestCase):
    def test_six_topology_parity_exact_match(self) -> None:
        readings, policy = generate_shift_readings(count=24, seed=9812)
        report = run_topology_parity_probe(readings, policy)
        self.assertTrue(report.all_matched)
        self.assertEqual(report.max_heat_loss_diff, 0.0)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertEqual(
            set(report.outcomes.keys()),
            {"full", "single", "micro", "shuffled", "multi_tunnel", "padded"},
        )

    def test_padded_topology_matches_active_count_and_loss(self) -> None:
        readings, policy = generate_shift_readings(count=15, seed=101)
        report = run_topology_parity_probe(readings, policy)
        self.assertEqual(report.outcomes["padded"].active_count, 15)
        self.assertEqual(
            report.outcomes["padded"].total_heat_loss_dec,
            report.outcomes["full"].total_heat_loss_dec,
        )

    def test_multi_tunnel_and_single_item_weights_identical(self) -> None:
        readings, policy = generate_shift_readings(count=18, seed=202)
        report = run_topology_parity_probe(readings, policy)
        self.assertEqual(
            report.outcomes["single"].weights_after,
            report.outcomes["multi_tunnel"].weights_after,
        )

    def test_tracemalloc_memory_linearity_bounded(self) -> None:
        mem = run_memory_linearity_probe(small_items=80, large_items=320)
        self.assertTrue(mem.is_linear_bounded)
        self.assertGreater(mem.small_peak_kb, 0.0)
        self.assertGreater(mem.large_peak_kb, 0.0)

    def test_fault_replay_suite_all_faults_pass(self) -> None:
        faults = run_fault_replay_suite()
        self.assertTrue(faults.stale_epoch_rejected)
        self.assertTrue(faults.idempotent_replay_verified)
        self.assertTrue(faults.ice_plug_quarantined)
        self.assertTrue(faults.retraction_exact_match)
        self.assertTrue(faults.rollback_isolated_downstream)
        self.assertTrue(faults.all_faults_passed)

    def test_synthetic_shift_generator_is_deterministic(self) -> None:
        r1, p1 = generate_shift_readings(count=10, seed=555)
        r2, p2 = generate_shift_readings(count=10, seed=555)
        self.assertEqual(r1, r2)
        self.assertEqual(p1, p2)


if __name__ == "__main__":
    unittest.main()
