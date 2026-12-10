"""30-digit Decimal canonical pairwise folding and exact late-pipe retraction."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ice_slurry_mine.drift_tunnel_sum.contracts import (
    DriftSumError,
    SegmentContribution,
    ShiftHeatRollup,
    TunnelHeatAggregate,
)
from ice_slurry_mine.slurry_enthalpy.contracts import SegmentEnthalpyRecord

DECIMAL_PRECISION = 30
_QUANT = Decimal("1e-18")


def _dec_from_float(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def pairwise_decimal_sum(values: Sequence[Decimal]) -> Decimal:
    """Fold a sequence of Decimals via balanced binary pairwise tree in 30-digit context."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        if not values:
            return Decimal("0")
        level: List[Decimal] = list(values)
        while len(level) > 1:
            nxt: List[Decimal] = []
            idx = 0
            limit = len(level)
            while idx < limit:
                if idx + 1 < limit:
                    nxt.append(level[idx] + level[idx + 1])
                else:
                    nxt.append(level[idx])
                idx += 2
            level = nxt
        return level[0].normalize()


def build_contributions(
    records: Iterable[SegmentEnthalpyRecord],
    attenuation_by_reading: Optional[Dict[str, float]] = None,
) -> Tuple[SegmentContribution, ...]:
    """Convert normalized enthalpy records into canonically sorted Decimal contributions."""
    att_map = attenuation_by_reading or {}
    contribs: List[SegmentContribution] = []
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        for rec in records:
            att = _dec_from_float(att_map.get(rec.reading_id, 1.0))
            if att < Decimal("0"):
                raise DriftSumError(f"Negative attenuation factor for {rec.reading_id}")
            contribs.append(
                SegmentContribution(
                    reading_id=rec.reading_id,
                    mine_level_m=rec.mine_level_m,
                    tunnel_id=rec.tunnel_id,
                    pipe_segment_id=rec.pipe_segment_id,
                    heat_loss_dec=_dec_from_float(rec.observed_loss_kw),
                    capacity_dec=_dec_from_float(rec.slurry_cooling_capacity_kw),
                    attenuation_factor=att,
                )
            )
    contribs.sort(key=lambda c: c.canonical_key())
    return tuple(contribs)


def fold_tunnel_rollups(
    shift_id: str,
    contributions: Iterable[SegmentContribution],
    calibration_epoch: int = 1,
    retracted_count: int = 0,
) -> ShiftHeatRollup:
    """Deterministically fold active segment contributions across mine tunnels."""
    if not shift_id.strip():
        raise DriftSumError("shift_id must be non-empty")
    ordered = sorted(contributions, key=lambda c: c.canonical_key())
    by_tunnel: Dict[str, List[SegmentContribution]] = {}
    for item in ordered:
        by_tunnel.setdefault(item.tunnel_id, []).append(item)

    per_tunnel: Dict[str, TunnelHeatAggregate] = {}
    all_loss_values: List[Decimal] = []
    all_cap_values: List[Decimal] = []

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        for tunnel_id in sorted(by_tunnel):
            t_items = by_tunnel[tunnel_id]
            t_losses = [c.effective_loss_dec() for c in t_items]
            t_caps = [c.capacity_dec for c in t_items]
            t_loss_sum = pairwise_decimal_sum(t_losses).quantize(_QUANT)
            t_cap_sum = pairwise_decimal_sum(t_caps).quantize(_QUANT)
            mean_loss = float(t_loss_sum / Decimal(len(t_items)))
            per_tunnel[tunnel_id] = TunnelHeatAggregate(
                tunnel_id=tunnel_id,
                active_count=len(t_items),
                total_heat_loss_dec=format(t_loss_sum, "f"),
                total_capacity_dec=format(t_cap_sum, "f"),
                mean_heat_loss_kw=mean_loss,
                reading_ids=tuple(c.reading_id for c in t_items),
            )
            all_loss_values.extend(t_losses)
            all_cap_values.extend(t_caps)

        # Canonical global fold over the full sorted segment list ensures that
        # partitioning by tunnel or chunk size produces bit-identical totals.
        global_loss = pairwise_decimal_sum(all_loss_values).quantize(_QUANT)
        global_cap = pairwise_decimal_sum(all_cap_values).quantize(_QUANT)

    return ShiftHeatRollup(
        shift_id=shift_id,
        calibration_epoch=calibration_epoch,
        active_count=len(ordered),
        total_heat_loss_dec=format(global_loss, "f"),
        total_heat_loss_kw=float(global_loss),
        total_capacity_dec=format(global_cap, "f"),
        per_tunnel=per_tunnel,
        retracted_count=retracted_count,
    )


def retract_contributions(
    existing: Iterable[SegmentContribution],
    retract_reading_ids: Iterable[str],
) -> Tuple[Tuple[SegmentContribution, ...], int]:
    """Remove retracted reading IDs and return remaining canonically ordered contributions."""
    retract_set: Set[str] = set(retract_reading_ids)
    kept: List[SegmentContribution] = []
    removed = 0
    for item in existing:
        if item.reading_id in retract_set:
            removed += 1
        else:
            kept.append(item)
    kept.sort(key=lambda c: c.canonical_key())
    return tuple(kept), removed


class DriftTunnelLedger:
    """In-memory canonical Decimal ledger supporting incremental folds, retraction, and rollback."""

    def __init__(self, shift_id: str, calibration_epoch: int = 1) -> None:
        if not shift_id.strip():
            raise DriftSumError("shift_id must be non-empty")
        self._shift_id = shift_id
        self._calibration_epoch = calibration_epoch
        self._by_id: Dict[str, SegmentContribution] = {}
        self._retracted_ids: Set[str] = set()

    @property
    def calibration_epoch(self) -> int:
        return self._calibration_epoch

    def add_contributions(
        self,
        contributions: Iterable[SegmentContribution],
        calibration_epoch: int,
    ) -> ShiftHeatRollup:
        if calibration_epoch < self._calibration_epoch:
            raise DriftSumError(
                f"Stale calibration_epoch {calibration_epoch} < active {self._calibration_epoch}"
            )
        self._calibration_epoch = calibration_epoch
        for item in contributions:
            if item.reading_id in self._retracted_ids:
                continue
            self._by_id[item.reading_id] = item
        return self.snapshot()

    def retract_readings(self, reading_ids: Iterable[str]) -> ShiftHeatRollup:
        for rid in reading_ids:
            self._retracted_ids.add(rid)
            self._by_id.pop(rid, None)
        return self.snapshot()

    def rollback_to_epoch(
        self,
        target_epoch: int,
        retained_contributions: Optional[Iterable[SegmentContribution]] = None,
    ) -> ShiftHeatRollup:
        """Reset ledger state on checkpoint rollback to isolate stale segments."""
        if target_epoch < 0:
            raise DriftSumError("target_epoch must be non-negative")
        self._calibration_epoch = target_epoch
        self._by_id.clear()
        self._retracted_ids.clear()
        if retained_contributions is not None:
            for item in retained_contributions:
                self._by_id[item.reading_id] = item
        return self.snapshot()

    def snapshot(self) -> ShiftHeatRollup:
        return fold_tunnel_rollups(
            shift_id=self._shift_id,
            contributions=self._by_id.values(),
            calibration_epoch=self._calibration_epoch,
            retracted_count=len(self._retracted_ids),
        )

    def clone(self) -> "DriftTunnelLedger":
        """Return an independent copy for transactional staging before commit."""
        other = DriftTunnelLedger(self._shift_id, calibration_epoch=self._calibration_epoch)
        other._by_id = dict(self._by_id)
        other._retracted_ids = set(self._retracted_ids)
        return other

    def adopt(self, other: "DriftTunnelLedger") -> None:
        """Overwrite this ledger with another's committed contents."""
        if other._shift_id != self._shift_id:
            raise DriftSumError("Cannot adopt a ledger for a different shift")
        self._calibration_epoch = other._calibration_epoch
        self._by_id = dict(other._by_id)
        self._retracted_ids = set(other._retracted_ids)
