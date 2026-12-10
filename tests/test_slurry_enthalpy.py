"""Unit tests for slurry_enthalpy shifted moments, parallel merge, and thermal weighting."""

from __future__ import annotations

import math
import unittest

from ice_slurry_mine.shaft_pipe_frames import (
    PipeSegmentReading,
    ShiftWindowPolicy,
    filter_and_frame_readings,
)
from ice_slurry_mine.slurry_enthalpy import (
    EnthalpyError,
    ThermalNormalizationConfig,
    compute_shifted_moments,
    merge_moment_stats,
    normalize_pipe_slice,
    safe_thermal_weights,
    standardize_value,
)


def _reading(rid: str, ice: float, dt: float, flow: float, pd: float = 45.0) -> PipeSegmentReading:
    return PipeSegmentReading(
        reading_id=rid,
        mine_level_m=950,
        tunnel_id="east-drift-01",
        pipe_segment_id=f"seg-{rid}",
        sample_ts=1100.0,
        ice_fraction=ice,
        wall_delta_t_c=dt,
        mass_flow_kg_s=flow,
        pressure_drop_kpa=pd,
        observed_loss_kw=19.0,
    )


class TestSlurryEnthalpy(unittest.TestCase):
    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base = [1.0, 2.0, 3.0, 4.0, 5.0]
        offset = 1e9
        shifted = [offset + x for x in base]
        m_base = compute_shifted_moments(base)
        m_shifted = compute_shifted_moments(shifted)
        self.assertAlmostEqual(m_base.variance, 2.0, places=12)
        self.assertAlmostEqual(m_shifted.variance, m_base.variance, places=10)
        self.assertAlmostEqual(m_shifted.stddev, m_base.stddev, places=10)

    def test_parallel_moment_merge_matches_full_pass(self) -> None:
        values = [37.2, 38.4, 38.8, 39.1, 39.6, 40.3, 44.6, 45.2, 46.0]
        full = compute_shifted_moments(values)
        parts = [
            compute_shifted_moments(values[:2]),
            compute_shifted_moments(values[2:6]),
            compute_shifted_moments(values[6:]),
        ]
        merged = merge_moment_stats(reversed(parts))
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=12)
        self.assertAlmostEqual(merged.variance, full.variance, places=12)
        self.assertAlmostEqual(merged.stddev, full.stddev, places=12)

    def test_zero_variance_and_empty_slice_guards(self) -> None:
        const_stats = compute_shifted_moments([42.0, 42.0, 42.0, 42.0])
        self.assertTrue(const_stats.is_degenerate)
        self.assertEqual(standardize_value(42.0, const_stats), 0.0)

        policy = ShiftWindowPolicy(shift_id="empty", window_start_ts=1000.0, window_cutoff_ts=2000.0)
        empty_slice = filter_and_frame_readings([], policy)
        summary = normalize_pipe_slice(empty_slice)
        self.assertTrue(summary.empty_level_guarded)
        self.assertEqual(summary.active_count, 0)
        self.assertEqual(summary.records, ())

    def test_safe_thermal_weights_extreme_spikes_and_underflow(self) -> None:
        high = safe_thermal_weights([10000.0, 10000.0, -10000.0], scale=1.0)
        self.assertAlmostEqual(sum(high), 1.0, places=12)
        self.assertAlmostEqual(high[0], 0.5, places=12)
        self.assertAlmostEqual(high[1], 0.5, places=12)
        self.assertEqual(high[2], 0.0)

        low = safe_thermal_weights([-5000.0, -5001.0, -5002.0], scale=1.0)
        self.assertTrue(all(math.isfinite(w) for w in low))
        self.assertAlmostEqual(sum(low), 1.0, places=12)

    def test_normalize_pipe_slice_with_reference_moments_is_partition_invariant(self) -> None:
        policy = ShiftWindowPolicy(shift_id="s1", window_start_ts=1000.0, window_cutoff_ts=2000.0)
        items = [
            _reading("r1", 0.22, 38.0, 13.5),
            _reading("r2", 0.25, 39.5, 14.0),
            _reading("r3", 0.28, 41.0, 14.8),
            _reading("r4", 0.24, 38.9, 13.9),
        ]
        framed = filter_and_frame_readings(items, policy)
        full_summary = normalize_pipe_slice(framed)
        ref = {
            "ice_fraction": full_summary.ice_moments,
            "wall_delta_t_c": full_summary.delta_t_moments,
            "mass_flow_kg_s": full_summary.flow_moments,
        }
        part_slice = filter_and_frame_readings(items[:2], policy)
        part_summary = normalize_pipe_slice(part_slice, reference_moments=ref)
        self.assertAlmostEqual(part_summary.records[0].z_ice_fraction, full_summary.records[0].z_ice_fraction, places=12)
        self.assertAlmostEqual(part_summary.records[1].z_wall_delta_t, full_summary.records[1].z_wall_delta_t, places=12)

    def test_invalid_inputs_raise_enthalpy_error(self) -> None:
        with self.assertRaises(EnthalpyError):
            compute_shifted_moments([1.0, math.inf])
        with self.assertRaises(EnthalpyError):
            safe_thermal_weights([1.0, 2.0], scale=0.0)
        with self.assertRaises(EnthalpyError):
            ThermalNormalizationConfig(variance_floor=-1.0).validate()


if __name__ == "__main__":
    unittest.main()
