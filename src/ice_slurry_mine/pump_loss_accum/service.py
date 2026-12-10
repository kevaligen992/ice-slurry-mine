"""Decimal microbatch gradient accumulation, L2 norm capping, and epoch fencing."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ice_slurry_mine.drift_tunnel_sum.service import DECIMAL_PRECISION, pairwise_decimal_sum
from ice_slurry_mine.pump_loss_accum.contracts import (
    AccumulatorConfig,
    GradientSample,
    PumpLossAccumError,
    ShiftStepReceipt,
    StaleEpochError,
)
from ice_slurry_mine.slurry_enthalpy.contracts import SegmentEnthalpyRecord

DEFAULT_WEIGHTS: Tuple[float, float, float, float] = (18.0, 1.2, 2.4, -0.8)
_DIM = 4


def _dec(val: float) -> Decimal:
    return Decimal(repr(float(val)))


def scheduled_learning_rate(base_lr: float, decay_rate: float, step_index: int) -> float:
    """Inverse-time shift decay schedule."""
    if step_index < 0:
        raise PumpLossAccumError("step_index must be non-negative")
    return base_lr / (1.0 + decay_rate * float(step_index))


def predict_segment_loss(
    record: SegmentEnthalpyRecord,
    weights: Tuple[float, float, float, float],
) -> float:
    """Predict along-pipe cooling loss (kW) from standardized enthalpy features."""
    if len(weights) != _DIM:
        raise PumpLossAccumError("weights must have length 4")
    return (
        weights[0]
        + weights[1] * record.z_ice_fraction
        + weights[2] * record.z_wall_delta_t
        + weights[3] * record.z_mass_flow
    )


def compute_segment_gradient(
    record: SegmentEnthalpyRecord,
    weights: Tuple[float, float, float, float],
    attenuation_weight: float = 1.0,
) -> GradientSample:
    """Compute exact Decimal squared-error gradient for one active pipe segment."""
    if attenuation_weight < 0.0 or not math.isfinite(attenuation_weight):
        raise PumpLossAccumError("attenuation_weight must be finite and non-negative")
    if len(weights) != _DIM:
        raise PumpLossAccumError("weights must have length 4")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        features = (
            Decimal("1"),
            _dec(record.z_ice_fraction),
            _dec(record.z_wall_delta_t),
            _dec(record.z_mass_flow),
        )
        w_dec = tuple(_dec(w) for w in weights)
        pred = sum(w_dec[i] * features[i] for i in range(_DIM))
        err = pred - _dec(record.observed_loss_kw)
        att = _dec(attenuation_weight)
        # Factor of 2 * err * feature * attenuation_weight
        grads = tuple(format(Decimal("2") * err * features[i] * att, "f") for i in range(_DIM))
        sq_err = format(err * err * att, "f")

    return GradientSample(
        reading_id=record.reading_id,
        canonical_key=(
            record.mine_level_m,
            record.tunnel_id,
            record.pipe_segment_id,
            record.reading_id,
        ),
        grad_dec=grads,
        squared_error_dec=sq_err,
        attenuation_weight=attenuation_weight,
    )


def clip_l2_vector(
    vector: Sequence[Decimal],
    max_norm: float,
) -> Tuple[Tuple[Decimal, ...], float, float, bool]:
    """Apply global L2 norm cap at the shift step boundary."""
    if max_norm <= 0.0:
        raise PumpLossAccumError("max_norm must be positive")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        sq_sum = sum(v * v for v in vector)
        raw_norm = sq_sum.sqrt() if sq_sum > Decimal("0") else Decimal("0")
        cap = _dec(max_norm)
        if raw_norm > cap and raw_norm > Decimal("0"):
            scale = cap / raw_norm
            clipped = tuple(v * scale for v in vector)
            clipped_norm = float(cap)
            return clipped, float(raw_norm), clipped_norm, True
        return tuple(vector), float(raw_norm), float(raw_norm), False


class PumpLossAccumulator:
    """Shift-boundary microbatch gradient accumulator with epoch fencing and rollback."""

    def __init__(
        self,
        config: Optional[AccumulatorConfig] = None,
        initial_weights: Tuple[float, float, float, float] = DEFAULT_WEIGHTS,
        calibration_epoch: int = 1,
        step_index: int = 0,
    ) -> None:
        self._config = config or AccumulatorConfig()
        self._config.validate()
        if len(initial_weights) != _DIM:
            raise PumpLossAccumError("initial_weights must have length 4")
        if step_index < 0:
            raise PumpLossAccumError("step_index must be non-negative")
        self._weights: Tuple[float, float, float, float] = tuple(float(w) for w in initial_weights)
        self._calibration_epoch = calibration_epoch
        self._step_index = int(step_index)
        self._pending: Dict[str, GradientSample] = {}

    @property
    def weights(self) -> Tuple[float, float, float, float]:
        return self._weights

    @property
    def calibration_epoch(self) -> int:
        return self._calibration_epoch

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def accumulate_microbatch(
        self,
        records: Iterable[SegmentEnthalpyRecord],
        calibration_epoch: int,
        attenuation_by_reading: Optional[Dict[str, float]] = None,
    ) -> int:
        """Buffer exact Decimal gradients for a microbatch without stepping weights."""
        if calibration_epoch < self._calibration_epoch:
            raise StaleEpochError(
                f"Rejected stale microbatch epoch {calibration_epoch} < active {self._calibration_epoch}"
            )
        if calibration_epoch > self._calibration_epoch:
            # Advance fence and drop any uncommitted stale samples from prior epochs.
            self._calibration_epoch = calibration_epoch
            self._pending.clear()

        att_map = attenuation_by_reading or {}
        added = 0
        for rec in records:
            att = att_map.get(rec.reading_id, 1.0)
            sample = compute_segment_gradient(rec, self._weights, attenuation_weight=att)
            self._pending[sample.reading_id] = sample
            added += 1
        return added

    def apply_shift_step(self, shift_id: str, calibration_epoch: int) -> ShiftStepReceipt:
        """Reduce all buffered microbatch gradients canonically, clip once, and step."""
        if calibration_epoch < self._calibration_epoch:
            raise StaleEpochError(
                f"Cannot apply step for stale epoch {calibration_epoch} < active {self._calibration_epoch}"
            )
        self._calibration_epoch = calibration_epoch
        before = self._weights
        if not self._pending:
            # A genuinely empty batch performs no weight update and therefore must
            # not consume a decay step: the inverse-time schedule is driven by the
            # business step counter, not by the raw epoch number.  Report the rate
            # of the step actually in force so consecutive empties stay identical.
            return ShiftStepReceipt(
                shift_id=shift_id,
                calibration_epoch=self._calibration_epoch,
                step_index=self._step_index,
                sample_count=0,
                effective_lr=scheduled_learning_rate(
                    self._config.base_lr, self._config.decay_rate, self._step_index
                ),
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                mean_squared_error=0.0,
                weights_before=before,
                weights_after=before,
            )

        effective_lr = scheduled_learning_rate(
            self._config.base_lr, self._config.decay_rate, self._step_index
        )

        ordered = sorted(self._pending.values(), key=lambda s: s.canonical_key)
        count = len(ordered)

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            ctx.rounding = ROUND_HALF_EVEN
            n_dec = Decimal(count)
            mean_grads: List[Decimal] = []
            for dim_idx in range(_DIM):
                col = [Decimal(s.grad_dec[dim_idx]) for s in ordered]
                g_mean = pairwise_decimal_sum(col) / n_dec
                if dim_idx > 0:
                    g_mean = g_mean + _dec(self._config.l2_reg) * _dec(before[dim_idx])
                mean_grads.append(g_mean)

            mse_dec = pairwise_decimal_sum([Decimal(s.squared_error_dec) for s in ordered]) / n_dec
            clipped_grads, raw_norm, clipped_norm, was_clipped = clip_l2_vector(
                mean_grads, self._config.max_grad_norm
            )
            lr_dec = _dec(effective_lr)
            updated = tuple(
                float(_dec(before[i]) - lr_dec * clipped_grads[i]) for i in range(_DIM)
            )

        self._weights = updated
        self._step_index += 1
        self._pending.clear()

        return ShiftStepReceipt(
            shift_id=shift_id,
            calibration_epoch=self._calibration_epoch,
            step_index=self._step_index,
            sample_count=count,
            effective_lr=effective_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            mean_squared_error=float(mse_dec),
            weights_before=before,
            weights_after=updated,
        )

    def rollback_to_epoch(
        self,
        target_epoch: int,
        restored_weights: Tuple[float, float, float, float],
        restored_step_index: Optional[int] = None,
    ) -> None:
        """Clear pending microbatch gradients and restore fenced weights on rollback."""
        if target_epoch < 0:
            raise PumpLossAccumError("target_epoch must be non-negative")
        if len(restored_weights) != _DIM:
            raise PumpLossAccumError("restored_weights must have length 4")
        self._pending.clear()
        self._calibration_epoch = target_epoch
        self._weights = tuple(float(w) for w in restored_weights)
        if restored_step_index is None:
            self._step_index = 0
        else:
            self._step_index = max(0, int(restored_step_index))

    def snapshot_state(self) -> Dict[str, object]:
        """Return a JSON-serialisable checkpoint of weights, epoch fence, and decay cursor."""
        return {
            "weights": list(self._weights),
            "calibration_epoch": self._calibration_epoch,
            "step_index": self._step_index,
            "pending_reading_ids": sorted(self._pending),
        }

    def clone(self) -> "PumpLossAccumulator":
        """Return an independent copy (pending clues dropped) for transactional staging."""
        return PumpLossAccumulator(
            config=self._config,
            initial_weights=self._weights,
            calibration_epoch=self._calibration_epoch,
            step_index=self._step_index,
        )

    def adopt(self, other: "PumpLossAccumulator") -> None:
        """Overwrite this accumulator with another's committed state."""
        if len(other._weights) != _DIM:
            raise PumpLossAccumError("adopted weights must have length 4")
        self._weights = tuple(other._weights)
        self._calibration_epoch = other._calibration_epoch
        self._step_index = other._step_index
        self._pending = dict(other._pending)
