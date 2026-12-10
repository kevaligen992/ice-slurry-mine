"""Causal shift-window filtering, mask isolation, and canonical ordering for pipe frames."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from ice_slurry_mine.shaft_pipe_frames.contracts import (
    FramedPipeSlice,
    PipeFrameError,
    PipeSegmentReading,
    ShiftWindowPolicy,
    SliceAudit,
)


def canonical_reading_key(reading: PipeSegmentReading) -> Tuple[int, str, str, float, str]:
    """Deterministic ordering key across shaft levels, tunnels, and pipe segments."""
    return (
        reading.mine_level_m,
        reading.tunnel_id,
        reading.pipe_segment_id,
        reading.sample_ts,
        reading.reading_id,
    )


def _is_finite_reading(reading: PipeSegmentReading) -> bool:
    numeric_values = (
        reading.sample_ts,
        reading.ice_fraction,
        reading.wall_delta_t_c,
        reading.mass_flow_kg_s,
        reading.pressure_drop_kpa,
        reading.observed_loss_kw,
    )
    return all(math.isfinite(val) for val in numeric_values)


def parse_reading_dict(payload: Dict[str, Any]) -> PipeSegmentReading:
    """Construct a PipeSegmentReading from a JSON-compatible dictionary."""
    required = (
        "reading_id",
        "mine_level_m",
        "tunnel_id",
        "pipe_segment_id",
        "sample_ts",
        "ice_fraction",
        "wall_delta_t_c",
        "mass_flow_kg_s",
        "pressure_drop_kpa",
        "observed_loss_kw",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise PipeFrameError(f"Missing required telemetry fields: {', '.join(missing)}")
    return PipeSegmentReading(
        reading_id=str(payload["reading_id"]),
        mine_level_m=int(payload["mine_level_m"]),
        tunnel_id=str(payload["tunnel_id"]),
        pipe_segment_id=str(payload["pipe_segment_id"]),
        sample_ts=float(payload["sample_ts"]),
        ice_fraction=float(payload["ice_fraction"]),
        wall_delta_t_c=float(payload["wall_delta_t_c"]),
        mass_flow_kg_s=float(payload["mass_flow_kg_s"]),
        pressure_drop_kpa=float(payload["pressure_drop_kpa"]),
        observed_loss_kw=float(payload["observed_loss_kw"]),
        sensor_mask=int(payload.get("sensor_mask", 1)),
        is_flush_cycle=bool(payload.get("is_flush_cycle", False)),
        is_padding=bool(payload.get("is_padding", False)),
    )


def filter_and_frame_readings(
    readings: Iterable[PipeSegmentReading],
    policy: ShiftWindowPolicy,
) -> FramedPipeSlice:
    """Apply causal cutoff, flush/padding mask exclusion, deduplication, and canonical sort."""
    policy.validate()
    raw_list = list(readings)
    dropped_future = 0
    dropped_before = 0
    dropped_flush = 0
    dropped_padding = 0
    dropped_non_finite = 0
    dropped_duplicate = 0
    dropped_level = 0

    # Pre-sort by canonical key before deduplication so duplicate-ID resolution
    # is invariant to arrival or shard permutation order.
    staged: List[PipeSegmentReading] = []
    for item in raw_list:
        if not _is_finite_reading(item):
            dropped_non_finite += 1
            continue
        if policy.exclude_padding and (item.is_padding or item.sensor_mask <= 0):
            dropped_padding += 1
            continue
        if policy.exclude_flush_cycles and item.is_flush_cycle:
            dropped_flush += 1
            continue
        if item.sample_ts > policy.window_cutoff_ts:
            dropped_future += 1
            continue
        if item.sample_ts < policy.window_start_ts:
            dropped_before += 1
            continue
        if item.mine_level_m < policy.min_level_m or item.mine_level_m > policy.max_level_m:
            dropped_level += 1
            continue
        staged.append(item)

    staged.sort(key=canonical_reading_key)

    deduped: List[PipeSegmentReading] = []
    seen_ids = set()
    for item in staged:
        if item.reading_id in seen_ids:
            dropped_duplicate += 1
            continue
        seen_ids.add(item.reading_id)
        deduped.append(item)

    tunnels = tuple(sorted({item.tunnel_id for item in deduped}))
    audit = SliceAudit(
        total_received=len(raw_list),
        active_count=len(deduped),
        dropped_future_causal=dropped_future,
        dropped_before_window=dropped_before,
        dropped_flush_cycle=dropped_flush,
        dropped_padding_or_mask=dropped_padding,
        dropped_non_finite=dropped_non_finite,
        dropped_duplicate_id=dropped_duplicate,
        dropped_out_of_level=dropped_level,
    )
    return FramedPipeSlice(
        shift_id=policy.shift_id,
        window_start_ts=policy.window_start_ts,
        window_cutoff_ts=policy.window_cutoff_ts,
        readings=tuple(deduped),
        audit=audit,
        tunnel_ids=tunnels,
    )


def slice_into_microbatches(
    framed: FramedPipeSlice,
    chunk_size: int,
) -> List[FramedPipeSlice]:
    """Partition an already-framed slice into deterministic contiguous chunks."""
    if chunk_size <= 0:
        raise PipeFrameError("chunk_size must be a positive integer")
    if not framed.readings:
        return []
    chunks: List[FramedPipeSlice] = []
    total = len(framed.readings)
    for start in range(0, total, chunk_size):
        sub_readings = framed.readings[start : start + chunk_size]
        sub_tunnels = tuple(sorted({r.tunnel_id for r in sub_readings}))
        sub_audit = SliceAudit(
            total_received=len(sub_readings),
            active_count=len(sub_readings),
        )
        chunks.append(
            FramedPipeSlice(
                shift_id=framed.shift_id,
                window_start_ts=framed.window_start_ts,
                window_cutoff_ts=framed.window_cutoff_ts,
                readings=sub_readings,
                audit=sub_audit,
                tunnel_ids=sub_tunnels,
            )
        )
    return chunks


def group_by_tunnel(framed: FramedPipeSlice) -> Dict[str, FramedPipeSlice]:
    """Partition framed pipe readings into per-tunnel slices in canonical tunnel order."""
    buckets: Dict[str, List[PipeSegmentReading]] = {}
    for item in framed.readings:
        buckets.setdefault(item.tunnel_id, []).append(item)
    grouped: Dict[str, FramedPipeSlice] = {}
    for tunnel_id in sorted(buckets):
        items = tuple(buckets[tunnel_id])
        grouped[tunnel_id] = FramedPipeSlice(
            shift_id=framed.shift_id,
            window_start_ts=framed.window_start_ts,
            window_cutoff_ts=framed.window_cutoff_ts,
            readings=items,
            audit=SliceAudit(total_received=len(items), active_count=len(items)),
            tunnel_ids=(tunnel_id,),
        )
    return grouped
