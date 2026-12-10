"""Unit tests for shaft_pipe_frames causal windowing, mask isolation, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from ice_slurry_mine.shaft_pipe_frames import (
    PipeFrameError,
    PipeSegmentReading,
    ShiftWindowPolicy,
    filter_and_frame_readings,
    group_by_tunnel,
    parse_reading_dict,
    slice_into_microbatches,
)


def _make_reading(
    rid: str,
    ts: float = 1050.0,
    level: int = 950,
    tunnel: str = "east-drift-01",
    segment: str = "seg-A01",
    mask: int = 1,
    flush: bool = False,
    padding: bool = False,
    loss: float = 18.5,
) -> PipeSegmentReading:
    return PipeSegmentReading(
        reading_id=rid,
        mine_level_m=level,
        tunnel_id=tunnel,
        pipe_segment_id=segment,
        sample_ts=ts,
        ice_fraction=0.25,
        wall_delta_t_c=38.0,
        mass_flow_kg_s=14.0,
        pressure_drop_kpa=45.0,
        observed_loss_kw=loss,
        sensor_mask=mask,
        is_flush_cycle=flush,
        is_padding=padding,
    )


class TestShaftPipeFrames(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = ShiftWindowPolicy(
            shift_id="shift-L950",
            window_start_ts=1000.0,
            window_cutoff_ts=2000.0,
        )

    def test_causal_window_rejects_future_and_early_readings(self) -> None:
        items = [
            _make_reading("early", ts=999.5),
            _make_reading("on-start", ts=1000.0),
            _make_reading("on-cutoff", ts=2000.0),
            _make_reading("future-leak", ts=2000.1),
        ]
        framed = filter_and_frame_readings(items, self.policy)
        self.assertEqual([r.reading_id for r in framed.readings], ["on-start", "on-cutoff"])
        self.assertEqual(framed.audit.dropped_before_window, 1)
        self.assertEqual(framed.audit.dropped_future_causal, 1)

    def test_flush_padding_and_zero_mask_have_zero_contribution(self) -> None:
        items = [
            _make_reading("active-1", ts=1100.0),
            _make_reading("flush-1", ts=1110.0, flush=True, loss=99.0),
            _make_reading("pad-1", ts=1120.0, padding=True, loss=88.0),
            _make_reading("masked-1", ts=1130.0, mask=0, loss=77.0),
            _make_reading("nan-1", ts=1140.0, loss=math.nan),
        ]
        framed = filter_and_frame_readings(items, self.policy)
        self.assertEqual(framed.audit.active_count, 1)
        self.assertEqual(framed.readings[0].reading_id, "active-1")
        self.assertEqual(framed.audit.dropped_flush_cycle, 1)
        self.assertEqual(framed.audit.dropped_padding_or_mask, 2)
        self.assertEqual(framed.audit.dropped_non_finite, 1)

    def test_canonical_ordering_is_permutation_invariant(self) -> None:
        base = [
            _make_reading("r3", ts=1300.0, level=1120, tunnel="west-02", segment="seg-B"),
            _make_reading("r1", ts=1200.0, level=950, tunnel="east-01", segment="seg-A"),
            _make_reading("r2", ts=1100.0, level=950, tunnel="west-02", segment="seg-A"),
        ]
        fwd = filter_and_frame_readings(base, self.policy)
        rev = filter_and_frame_readings(list(reversed(base)), self.policy)
        self.assertEqual(fwd.readings, rev.readings)
        self.assertEqual([r.reading_id for r in fwd.readings], ["r1", "r2", "r3"])

    def test_duplicate_reading_id_deduplication_is_order_invariant(self) -> None:
        a = _make_reading("dup-1", ts=1100.0, segment="seg-01", loss=18.0)
        b = _make_reading("dup-1", ts=1200.0, segment="seg-02", loss=25.0)
        f1 = filter_and_frame_readings([a, b], self.policy)
        f2 = filter_and_frame_readings([b, a], self.policy)
        self.assertEqual(f1.readings, f2.readings)
        self.assertEqual(f1.audit.dropped_duplicate_id, 1)
        self.assertEqual(f1.readings[0].observed_loss_kw, 18.0)

    def test_microbatch_slicing_and_tunnel_grouping(self) -> None:
        items = [
            _make_reading(f"r{i}", ts=1100.0 + i * 10, tunnel="east" if i % 2 == 0 else "west")
            for i in range(5)
        ]
        framed = filter_and_frame_readings(items, self.policy)
        chunks = slice_into_microbatches(framed, 2)
        self.assertEqual([len(c.readings) for c in chunks], [2, 2, 1])
        grouped = group_by_tunnel(framed)
        self.assertEqual(sorted(grouped.keys()), ["east", "west"])
        self.assertEqual(len(grouped["east"].readings), 3)
        self.assertEqual(len(grouped["west"].readings), 2)

    def test_invalid_policy_and_missing_payload_fields_raise(self) -> None:
        bad_policy = ShiftWindowPolicy(shift_id="s", window_start_ts=200.0, window_cutoff_ts=100.0)
        with self.assertRaises(PipeFrameError):
            filter_and_frame_readings([], bad_policy)
        with self.assertRaises(PipeFrameError):
            parse_reading_dict({"reading_id": "incomplete"})
        framed = filter_and_frame_readings([_make_reading("ok")], self.policy)
        with self.assertRaises(PipeFrameError):
            slice_into_microbatches(framed, 0)


if __name__ == "__main__":
    unittest.main()
