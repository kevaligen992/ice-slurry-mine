"""Deep-shaft ice-slurry pipe segment telemetry framing and causal window slicing."""

from ice_slurry_mine.shaft_pipe_frames.contracts import (
    FramedPipeSlice,
    PipeFrameError,
    PipeSegmentReading,
    ShiftWindowPolicy,
    SliceAudit,
)
from ice_slurry_mine.shaft_pipe_frames.service import (
    canonical_reading_key,
    filter_and_frame_readings,
    group_by_tunnel,
    parse_reading_dict,
    slice_into_microbatches,
)

__all__ = [
    "FramedPipeSlice",
    "PipeFrameError",
    "PipeSegmentReading",
    "ShiftWindowPolicy",
    "SliceAudit",
    "canonical_reading_key",
    "filter_and_frame_readings",
    "group_by_tunnel",
    "parse_reading_dict",
    "slice_into_microbatches",
]
