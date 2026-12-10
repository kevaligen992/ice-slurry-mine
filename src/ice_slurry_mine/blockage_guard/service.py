"""Ice-plug outlier detection, quarantine fencing, and safe pressure weight scaling."""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ice_slurry_mine.blockage_guard.contracts import (
    BlockageAssessment,
    BlockageGuardConfig,
    BlockageGuardError,
    QuarantinedPipeHold,
    StaleGuardEpochError,
)
from ice_slurry_mine.shaft_pipe_frames.contracts import PipeSegmentReading


def robust_median_and_mad(values: Sequence[float]) -> Tuple[float, float]:
    """Compute order-invariant median and median absolute deviation (MAD)."""
    if not values:
        return 0.0, 0.0
    for val in values:
        if not math.isfinite(val):
            raise BlockageGuardError("pressure values must be finite")
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    median = ordered[mid] if n % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
    deviations = sorted(abs(v - median) for v in ordered)
    mad = deviations[mid] if n % 2 == 1 else 0.5 * (deviations[mid - 1] + deviations[mid])
    return median, mad


def normalize_pressure_drop_weights(
    pressure_drops_kpa: Sequence[float],
    temperature: float = 25.0,
) -> Tuple[float, ...]:
    """Overflow/underflow-safe inverse pressure-drop weights using max-shifted exp."""
    if temperature <= 0.0:
        raise BlockageGuardError("temperature must be positive")
    n = len(pressure_drops_kpa)
    if n == 0:
        return ()
    for val in pressure_drops_kpa:
        if not math.isfinite(val):
            raise BlockageGuardError("pressure_drops_kpa must be finite")

    # Lower pressure drop gets higher healthy-flow weight: logit_i = -pressure_i / temp.
    logits = [-float(val) / temperature for val in pressure_drops_kpa]
    peak = max(logits)
    exps: List[float] = []
    for logit in logits:
        shifted = logit - peak
        exps.append(0.0 if shifted < -700.0 else math.exp(shifted))

    denom = math.fsum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(n)
        return tuple(uniform for _ in range(n))
    return tuple(val / denom for val in exps)


def _make_hold_id(shift_id: str, epoch: int, reading_id: str) -> str:
    digest = hashlib.sha256(f"{shift_id}:{epoch}:{reading_id}".encode("utf-8")).hexdigest()[:12]
    return f"hold-{digest}"


class BlockageGuardArbiter:
    """Epoch-fenced ice-plug detector and shard attenuation arbiter."""

    def __init__(
        self,
        config: Optional[BlockageGuardConfig] = None,
        calibration_epoch: int = 1,
    ) -> None:
        self._config = config or BlockageGuardConfig()
        self._config.validate()
        self._calibration_epoch = calibration_epoch
        self._active_holds: Dict[str, QuarantinedPipeHold] = {}

    @property
    def calibration_epoch(self) -> int:
        return self._calibration_epoch

    @property
    def active_holds(self) -> Tuple[QuarantinedPipeHold, ...]:
        return tuple(sorted(self._active_holds.values(), key=lambda h: (h.tunnel_id, h.reading_id)))

    def evaluate_readings(
        self,
        shift_id: str,
        readings: Sequence[PipeSegmentReading],
        calibration_epoch: int,
    ) -> BlockageAssessment:
        """Assess readings for ice-plug surges, quarantine severe plugs, and normalize weights."""
        if not shift_id.strip():
            raise BlockageGuardError("shift_id must be non-empty")
        if calibration_epoch < self._calibration_epoch:
            raise StaleGuardEpochError(
                f"Rejected stale blockage evaluation epoch {calibration_epoch} < active {self._calibration_epoch}"
            )
        self._calibration_epoch = calibration_epoch

        if not readings:
            return BlockageAssessment(
                shift_id=shift_id,
                calibration_epoch=calibration_epoch,
                attenuation_by_reading={},
                pressure_weights_by_reading={},
                holds=(),
                median_pressure_kpa=0.0,
                mad_pressure_kpa=0.0,
            )

        ordered = sorted(
            readings,
            key=lambda r: (r.mine_level_m, r.tunnel_id, r.pipe_segment_id, r.sample_ts, r.reading_id),
        )
        pressures = [r.pressure_drop_kpa for r in ordered]
        median_p, mad_p = robust_median_and_mad(pressures)
        # Scale factor 1.4826 converts MAD to consistent robust spread estimate.
        robust_scale = max(1.4826 * mad_p, 1.0)
        norm_weights = normalize_pressure_drop_weights(
            pressures, temperature=self._config.pressure_weight_temp
        )

        attenuation: Dict[str, float] = {}
        weight_map: Dict[str, float] = {}
        holds: List[QuarantinedPipeHold] = []

        for reading, p_weight in zip(ordered, norm_weights):
            weight_map[reading.reading_id] = p_weight
            z_robust = (reading.pressure_drop_kpa - median_p) / robust_scale
            is_hard_plug = (
                reading.pressure_drop_kpa >= self._config.hard_pressure_kpa
                or (
                    reading.ice_fraction >= self._config.max_ice_fraction_plug
                    and reading.mass_flow_kg_s <= self._config.min_flow_plug_kg_s
                )
            )
            is_soft_surge = (not is_hard_plug) and (z_robust >= self._config.mad_z_threshold)

            if is_hard_plug:
                factor = 0.0
                reason = "hard_ice_plug_quarantine"
            elif is_soft_surge:
                factor = self._config.soft_attenuation
                reason = "pressure_surge_attenuated"
            else:
                factor = 1.0
                reason = ""

            attenuation[reading.reading_id] = factor
            if reason:
                hold = QuarantinedPipeHold(
                    hold_id=_make_hold_id(shift_id, calibration_epoch, reading.reading_id),
                    shift_id=shift_id,
                    calibration_epoch=calibration_epoch,
                    reading_id=reading.reading_id,
                    tunnel_id=reading.tunnel_id,
                    pipe_segment_id=reading.pipe_segment_id,
                    reason=reason,
                    pressure_drop_kpa=reading.pressure_drop_kpa,
                    attenuation_factor=factor,
                )
                holds.append(hold)
                self._active_holds[hold.hold_id] = hold

        return BlockageAssessment(
            shift_id=shift_id,
            calibration_epoch=calibration_epoch,
            attenuation_by_reading=attenuation,
            pressure_weights_by_reading=weight_map,
            holds=tuple(holds),
            median_pressure_kpa=median_p,
            mad_pressure_kpa=mad_p,
        )

    def rollback_to_epoch(self, target_epoch: int) -> int:
        """Drop quarantine holds minted after target_epoch and fence active epoch."""
        if target_epoch < 0:
            raise BlockageGuardError("target_epoch must be non-negative")
        removed = 0
        for hid in list(self._active_holds.keys()):
            if self._active_holds[hid].calibration_epoch > target_epoch:
                del self._active_holds[hid]
                removed += 1
        self._calibration_epoch = target_epoch
        return removed

    def clone_at_epoch(self, epoch: int) -> "BlockageGuardArbiter":
        """Return a fresh arbiter fenced at ``epoch`` for transactional staging."""
        return BlockageGuardArbiter(config=self._config, calibration_epoch=epoch)

    def holds_by_reading(self) -> Dict[str, QuarantinedPipeHold]:
        """Return active holds keyed by reading ID (latest hold wins)."""
        latest: Dict[str, QuarantinedPipeHold] = {}
        for hold in sorted(self._active_holds.values(), key=lambda h: h.calibration_epoch):
            latest[hold.reading_id] = hold
        return latest

    def restore_holds(self, holds: Iterable[QuarantinedPipeHold], calibration_epoch: Optional[int] = None) -> None:
        """Repopulate holds (restart/rollback recovery) without re-evaluating readings."""
        for hold in holds:
            self._active_holds[hold.hold_id] = hold
        if calibration_epoch is not None:
            if calibration_epoch < 0:
                raise BlockageGuardError("calibration_epoch must be non-negative")
            self._calibration_epoch = calibration_epoch
