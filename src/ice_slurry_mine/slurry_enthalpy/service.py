"""Shifted centered moments, parallel merge, and overflow-safe thermal weighting."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ice_slurry_mine.shaft_pipe_frames.contracts import FramedPipeSlice, PipeSegmentReading
from ice_slurry_mine.slurry_enthalpy.contracts import (
    EnthalpyBatchSummary,
    EnthalpyError,
    MomentStats,
    SegmentEnthalpyRecord,
    ThermalNormalizationConfig,
)

_DEC_PRECISION = 30


def _to_dec(value: float) -> Decimal:
    return Decimal.from_float(float(value))


def compute_shifted_moments(
    values: Sequence[float],
    variance_floor: float = 1e-12,
) -> MomentStats:
    """Compute shift-invariant centered mean and variance without catastrophic cancellation."""
    if variance_floor <= 0.0:
        raise EnthalpyError("variance_floor must be positive")
    n = len(values)
    if n == 0:
        return MomentStats(
            count=0,
            mean=0.0,
            m2=0.0,
            variance=0.0,
            stddev=0.0,
            anchor_shift=0.0,
            is_degenerate=True,
        )

    for v in values:
        if not math.isfinite(v):
            raise EnthalpyError("moment inputs must be finite")

    # Sort copy for canonical shift anchor selection so order does not change anchor.
    ordered = sorted(values)
    anchor = ordered[n // 2]

    with localcontext() as ctx:
        ctx.prec = _DEC_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        anchor_dec = _to_dec(anchor)
        shifted = [_to_dec(v) - anchor_dec for v in ordered]
        n_dec = Decimal(n)
        shifted_mean = sum(shifted, Decimal(0)) / n_dec
        mean_dec = anchor_dec + shifted_mean
        m2_dec = sum((d - shifted_mean) * (d - shifted_mean) for d in shifted)
        var_dec = m2_dec / n_dec
        var_float = max(0.0, float(var_dec))
        is_deg = n < 2 or var_float <= variance_floor
        std_float = 0.0 if is_deg else math.sqrt(var_float)
        return MomentStats(
            count=n,
            mean=float(mean_dec),
            m2=float(m2_dec),
            variance=var_float,
            stddev=std_float,
            anchor_shift=anchor,
            is_degenerate=is_deg,
            mean_dec=format(mean_dec, "f"),
            m2_dec=format(m2_dec, "f"),
        )


def merge_moment_stats(
    partitions: Iterable[MomentStats],
    variance_floor: float = 1e-12,
) -> MomentStats:
    """Merge disjoint partition moment statistics with exact parallel combination."""
    if variance_floor <= 0.0:
        raise EnthalpyError("variance_floor must be positive")
    active = [p for p in partitions if p.count > 0]
    if not active:
        return MomentStats(
            count=0,
            mean=0.0,
            m2=0.0,
            variance=0.0,
            stddev=0.0,
            anchor_shift=0.0,
            is_degenerate=True,
        )

    with localcontext() as ctx:
        ctx.prec = _DEC_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        # Canonicalize merge order by (anchor_shift, count, mean) for order invariance.
        ordered = sorted(active, key=lambda s: (s.anchor_shift, s.count, s.mean))
        total_n = Decimal(ordered[0].count)
        combined_mean = Decimal(ordered[0].mean_dec)
        combined_m2 = Decimal(ordered[0].m2_dec)
        anchor = ordered[0].anchor_shift

        for part in ordered[1:]:
            part_n = Decimal(part.count)
            part_mean = Decimal(part.mean_dec)
            part_m2 = Decimal(part.m2_dec)
            delta = part_mean - combined_mean
            next_n = total_n + part_n
            combined_mean = combined_mean + delta * (part_n / next_n)
            combined_m2 = combined_m2 + part_m2 + (delta * delta) * (total_n * part_n / next_n)
            total_n = next_n

        var_dec = combined_m2 / total_n
        var_float = max(0.0, float(var_dec))
        count_int = int(total_n)
        is_deg = count_int < 2 or var_float <= variance_floor
        std_float = 0.0 if is_deg else math.sqrt(var_float)
        return MomentStats(
            count=count_int,
            mean=float(combined_mean),
            m2=float(combined_m2),
            variance=var_float,
            stddev=std_float,
            anchor_shift=anchor,
            is_degenerate=is_deg,
            mean_dec=format(combined_mean, "f"),
            m2_dec=format(combined_m2, "f"),
        )


def standardize_value(value: float, stats: MomentStats) -> float:
    """Standardize a scalar against MomentStats with zero-variance guard."""
    if stats.count == 0 or stats.is_degenerate or stats.stddev <= 0.0:
        return 0.0
    return (value - stats.mean) / stats.stddev


def safe_thermal_weights(
    thermal_scores: Sequence[float],
    scale: float = 0.25,
) -> Tuple[float, ...]:
    """Compute overflow/underflow-safe normalized exponential weights via max shift."""
    if scale <= 0.0:
        raise EnthalpyError("scale must be positive")
    n = len(thermal_scores)
    if n == 0:
        return ()
    for score in thermal_scores:
        if not math.isfinite(score):
            raise EnthalpyError("thermal scores must be finite")

    scaled = [score * scale for score in thermal_scores]
    peak = max(scaled)
    shifted_exps: List[float] = []
    for val in scaled:
        diff = val - peak
        # Clamp extreme negative exponents cleanly to 0.0 to avoid subnormal noise.
        shifted_exps.append(0.0 if diff < -700.0 else math.exp(diff))

    denom = math.fsum(shifted_exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(n)
        return tuple(uniform for _ in range(n))
    return tuple(val / denom for val in shifted_exps)


def _cooling_capacity_kw(reading: PipeSegmentReading, cfg: ThermalNormalizationConfig) -> float:
    """Estimate slurry cooling capacity (kW) from ice fraction, flow, and wall delta-T."""
    latent_term = max(0.0, reading.ice_fraction) * max(0.0, reading.mass_flow_kg_s) * cfg.latent_heat_coeff_kj_kg
    sensible_term = max(0.0, reading.mass_flow_kg_s) * max(0.0, reading.wall_delta_t_c) * cfg.wall_transfer_coeff
    return latent_term * 0.01 + sensible_term


def normalize_pipe_slice(
    framed: FramedPipeSlice,
    config: Optional[ThermalNormalizationConfig] = None,
    reference_moments: Optional[Dict[str, MomentStats]] = None,
) -> EnthalpyBatchSummary:
    """Normalize active pipe telemetry using shifted moments and thermal spike weights."""
    cfg = config or ThermalNormalizationConfig()
    cfg.validate()
    readings = framed.readings
    if not readings:
        empty = compute_shifted_moments([], cfg.variance_floor)
        return EnthalpyBatchSummary(
            shift_id=framed.shift_id,
            active_count=0,
            ice_moments=empty,
            delta_t_moments=empty,
            flow_moments=empty,
            records=(),
            empty_level_guarded=True,
        )

    if reference_moments is not None:
        ice_stats = reference_moments["ice_fraction"]
        dt_stats = reference_moments["wall_delta_t_c"]
        flow_stats = reference_moments["mass_flow_kg_s"]
    else:
        ice_stats = compute_shifted_moments([r.ice_fraction for r in readings], cfg.variance_floor)
        dt_stats = compute_shifted_moments([r.wall_delta_t_c for r in readings], cfg.variance_floor)
        flow_stats = compute_shifted_moments([r.mass_flow_kg_s for r in readings], cfg.variance_floor)

    thermal_scores = [r.wall_delta_t_c + 0.1 * r.pressure_drop_kpa for r in readings]
    weights = safe_thermal_weights(thermal_scores, scale=cfg.thermal_scale)

    records: List[SegmentEnthalpyRecord] = []
    for reading, weight in zip(readings, weights):
        records.append(
            SegmentEnthalpyRecord(
                reading_id=reading.reading_id,
                mine_level_m=reading.mine_level_m,
                tunnel_id=reading.tunnel_id,
                pipe_segment_id=reading.pipe_segment_id,
                z_ice_fraction=standardize_value(reading.ice_fraction, ice_stats),
                z_wall_delta_t=standardize_value(reading.wall_delta_t_c, dt_stats),
                z_mass_flow=standardize_value(reading.mass_flow_kg_s, flow_stats),
                thermal_weight=weight,
                slurry_cooling_capacity_kw=_cooling_capacity_kw(reading, cfg),
                observed_loss_kw=reading.observed_loss_kw,
                pressure_drop_kpa=reading.pressure_drop_kpa,
            )
        )

    return EnthalpyBatchSummary(
        shift_id=framed.shift_id,
        active_count=len(records),
        ice_moments=ice_stats,
        delta_t_moments=dt_stats,
        flow_moments=flow_stats,
        records=tuple(records),
        empty_level_guarded=False,
    )
