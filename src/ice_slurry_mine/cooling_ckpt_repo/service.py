"""SQLite WAL repository for shift epochs, idempotent pipe batches, and blockage holds."""

from __future__ import annotations

from decimal import Decimal
import json
import sqlite3
import time
from typing import List, Optional, Tuple

from ice_slurry_mine.blockage_guard.service import BlockageGuardArbiter
from ice_slurry_mine.cooling_ckpt_repo.contracts import (
    BatchCommitCommand,
    CommitReceipt,
    CoolingCkptError,
    EpochConflictError,
    EpochSnapshot,
    RetractionReceipt,
    RollbackReceipt,
)
from ice_slurry_mine.drift_tunnel_sum.service import DriftTunnelLedger, pairwise_decimal_sum
from ice_slurry_mine.pump_loss_accum.service import DEFAULT_WEIGHTS, PumpLossAccumulator

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cooling_epochs (
    shift_id TEXT NOT NULL,
    calibration_epoch INTEGER NOT NULL,
    model_weights_json TEXT NOT NULL,
    total_heat_loss_dec TEXT NOT NULL,
    active_segment_count INTEGER NOT NULL,
    status TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (shift_id, calibration_epoch)
);

CREATE TABLE IF NOT EXISTS pipe_batches (
    batch_key TEXT PRIMARY KEY,
    shift_id TEXT NOT NULL,
    calibration_epoch INTEGER NOT NULL,
    tunnel_id TEXT NOT NULL,
    reading_ids_json TEXT NOT NULL,
    heat_loss_dec TEXT NOT NULL,
    model_weights_json TEXT NOT NULL,
    active_count INTEGER NOT NULL,
    retracted INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS blockage_holds (
    hold_id TEXT PRIMARY KEY,
    shift_id TEXT NOT NULL,
    calibration_epoch INTEGER NOT NULL,
    reading_id TEXT NOT NULL,
    tunnel_id TEXT NOT NULL,
    pipe_segment_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    pressure_drop_kpa REAL NOT NULL,
    attenuation_factor REAL NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


def _parse_weights(raw_json: str) -> Tuple[float, float, float, float]:
    vals = json.loads(raw_json)
    return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))


class CoolingCheckpointRepo:
    """SQLite WAL checkpoint ledger with BEGIN IMMEDIATE optimistic concurrency."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(
            db_path,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        self._conn.close()

    def _active_epoch_row(self, shift_id: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            """
            SELECT * FROM cooling_epochs
            WHERE shift_id = ? AND status = 'COMMITTED'
            ORDER BY calibration_epoch DESC
            LIMIT 1
            """,
            (shift_id,),
        ).fetchone()

    def _recompute_active_totals(self, shift_id: str) -> Tuple[str, int]:
        rows = self._conn.execute(
            """
            SELECT heat_loss_dec, active_count FROM pipe_batches
            WHERE shift_id = ? AND retracted = 0
            ORDER BY batch_key ASC
            """,
            (shift_id,),
        ).fetchall()
        decimals = [Decimal(row["heat_loss_dec"]) for row in rows]
        total_dec = pairwise_decimal_sum(decimals)
        total_count = sum(int(row["active_count"]) for row in rows)
        return format(total_dec, "f"), total_count

    def commit_batch(self, cmd: BatchCommitCommand) -> CommitReceipt:
        """Atomically commit a pipe batch with idempotent replay and optimistic epoch guard."""
        if not cmd.batch_key.strip() or not cmd.shift_id.strip():
            raise CoolingCkptError("batch_key and shift_id must be non-empty")

        now = time.time()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute(
                "SELECT * FROM pipe_batches WHERE batch_key = ?",
                (cmd.batch_key,),
            ).fetchone()
            if existing is not None:
                latest = self._active_epoch_row(existing["shift_id"])
                epoch_num = int(latest["calibration_epoch"]) if latest else int(existing["calibration_epoch"])
                total_dec = str(latest["total_heat_loss_dec"]) if latest else str(existing["heat_loss_dec"])
                active_cnt = int(latest["active_segment_count"]) if latest else int(existing["active_count"])
                weights = _parse_weights(latest["model_weights_json"]) if latest else _parse_weights(existing["model_weights_json"])
                self._conn.execute("COMMIT;")
                return CommitReceipt(
                    batch_key=cmd.batch_key,
                    shift_id=str(existing["shift_id"]),
                    calibration_epoch=epoch_num,
                    total_heat_loss_dec=total_dec,
                    active_segment_count=active_cnt,
                    model_weights=weights,
                    idempotent_replay=True,
                    holds_recorded=0,
                )

            current = self._active_epoch_row(cmd.shift_id)
            current_epoch = int(current["calibration_epoch"]) if current else 0
            if cmd.expected_epoch != current_epoch:
                raise EpochConflictError(
                    f"Optimistic lock mismatch for {cmd.shift_id}: expected epoch {cmd.expected_epoch}, active is {current_epoch}"
                )

            next_epoch = current_epoch + 1
            weights_json = json.dumps(list(cmd.model_weights))
            self._conn.execute(
                """
                INSERT INTO pipe_batches (
                    batch_key, shift_id, calibration_epoch, tunnel_id,
                    reading_ids_json, heat_loss_dec, model_weights_json,
                    active_count, retracted, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    cmd.batch_key,
                    cmd.shift_id,
                    next_epoch,
                    cmd.tunnel_id,
                    json.dumps(list(cmd.reading_ids)),
                    cmd.heat_loss_dec,
                    weights_json,
                    cmd.active_count,
                    now,
                ),
            )

            holds_recorded = 0
            for hold in cmd.holds:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO blockage_holds (
                        hold_id, shift_id, calibration_epoch, reading_id,
                        tunnel_id, pipe_segment_id, reason, pressure_drop_kpa,
                        attenuation_factor, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)
                    """,
                    (
                        hold.hold_id,
                        cmd.shift_id,
                        next_epoch,
                        hold.reading_id,
                        hold.tunnel_id,
                        hold.pipe_segment_id,
                        hold.reason,
                        hold.pressure_drop_kpa,
                        hold.attenuation_factor,
                        now,
                    ),
                )
                holds_recorded += 1

            total_dec, total_count = self._recompute_active_totals(cmd.shift_id)
            self._conn.execute(
                """
                INSERT OR REPLACE INTO cooling_epochs (
                    shift_id, calibration_epoch, model_weights_json,
                    total_heat_loss_dec, active_segment_count, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?)
                """,
                (cmd.shift_id, next_epoch, weights_json, total_dec, total_count, now),
            )
            self._conn.execute("COMMIT;")
            return CommitReceipt(
                batch_key=cmd.batch_key,
                shift_id=cmd.shift_id,
                calibration_epoch=next_epoch,
                total_heat_loss_dec=total_dec,
                active_segment_count=total_count,
                model_weights=cmd.model_weights,
                idempotent_replay=False,
                holds_recorded=holds_recorded,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def retract_batch(self, batch_key: str) -> RetractionReceipt:
        """Retract a committed pipe batch and recompute exact shift heat loss."""
        now = time.time()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute(
                "SELECT * FROM pipe_batches WHERE batch_key = ?",
                (batch_key,),
            ).fetchone()
            if row is None:
                raise CoolingCkptError(f"Unknown batch_key: {batch_key}")

            shift_id = str(row["shift_id"])
            current = self._active_epoch_row(shift_id)
            current_epoch = int(current["calibration_epoch"]) if current else int(row["calibration_epoch"])
            if int(row["retracted"]) == 1:
                total_dec, total_count = self._recompute_active_totals(shift_id)
                self._conn.execute("COMMIT;")
                return RetractionReceipt(
                    batch_key=batch_key,
                    shift_id=shift_id,
                    new_calibration_epoch=current_epoch,
                    recomputed_heat_loss_dec=total_dec,
                    active_segment_count=total_count,
                    already_retracted=True,
                )

            self._conn.execute(
                "UPDATE pipe_batches SET retracted = 1 WHERE batch_key = ?",
                (batch_key,),
            )
            next_epoch = current_epoch + 1
            total_dec, total_count = self._recompute_active_totals(shift_id)
            weights_json = current["model_weights_json"] if current else json.dumps(list(DEFAULT_WEIGHTS))
            self._conn.execute(
                """
                INSERT OR REPLACE INTO cooling_epochs (
                    shift_id, calibration_epoch, model_weights_json,
                    total_heat_loss_dec, active_segment_count, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?)
                """,
                (shift_id, next_epoch, weights_json, total_dec, total_count, now),
            )
            self._conn.execute("COMMIT;")
            return RetractionReceipt(
                batch_key=batch_key,
                shift_id=shift_id,
                new_calibration_epoch=next_epoch,
                recomputed_heat_loss_dec=total_dec,
                active_segment_count=total_count,
                already_retracted=False,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def rollback_to_epoch(
        self,
        shift_id: str,
        target_epoch: int,
        accumulator: Optional[PumpLossAccumulator] = None,
        ledger: Optional[DriftTunnelLedger] = None,
        guard: Optional[BlockageGuardArbiter] = None,
    ) -> RollbackReceipt:
        """Roll back checkpoint state and isolate stale downstream accumulators/guards."""
        if target_epoch < 0:
            raise CoolingCkptError("target_epoch must be non-negative")

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            current = self._active_epoch_row(shift_id)
            if current is None:
                raise CoolingCkptError(f"No committed epochs found for shift {shift_id}")
            current_epoch = int(current["calibration_epoch"])
            if target_epoch > current_epoch:
                raise EpochConflictError(
                    f"Cannot rollback to future epoch {target_epoch} > current {current_epoch}"
                )

            if target_epoch == 0:
                restored_weights = DEFAULT_WEIGHTS
                restored_loss = "0"
            else:
                target_row = self._conn.execute(
                    "SELECT * FROM cooling_epochs WHERE shift_id = ? AND calibration_epoch = ?",
                    (shift_id, target_epoch),
                ).fetchone()
                if target_row is None:
                    raise CoolingCkptError(f"Target epoch {target_epoch} not found for shift {shift_id}")
                restored_weights = _parse_weights(target_row["model_weights_json"])
                restored_loss = str(target_row["total_heat_loss_dec"])

            self._conn.execute(
                """
                UPDATE cooling_epochs
                SET status = 'ROLLED_BACK'
                WHERE shift_id = ? AND calibration_epoch > ?
                """,
                (shift_id, target_epoch),
            )
            cur_batches = self._conn.execute(
                """
                UPDATE pipe_batches
                SET retracted = 1
                WHERE shift_id = ? AND calibration_epoch > ? AND retracted = 0
                """,
                (shift_id, target_epoch),
            )
            cur_holds = self._conn.execute(
                """
                UPDATE blockage_holds
                SET status = 'ROLLED_BACK'
                WHERE shift_id = ? AND calibration_epoch > ? AND status = 'ACTIVE'
                """,
                (shift_id, target_epoch),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

        # Synchronize downstream runtime modules so stale microbatch state cannot leak.
        if accumulator is not None:
            accumulator.rollback_to_epoch(target_epoch, restored_weights, restored_step_index=target_epoch)
        if ledger is not None:
            ledger.rollback_to_epoch(target_epoch)
        if guard is not None:
            guard.rollback_to_epoch(target_epoch)

        return RollbackReceipt(
            shift_id=shift_id,
            rolled_back_from_epoch=current_epoch,
            target_epoch=target_epoch,
            restored_weights=restored_weights,
            restored_heat_loss_dec=restored_loss,
            invalidated_batches=cur_batches.rowcount,
            invalidated_holds=cur_holds.rowcount,
        )

    def list_epochs(self, shift_id: Optional[str] = None) -> List[EpochSnapshot]:
        """Return committed and rolled-back epoch snapshots in deterministic order."""
        if shift_id:
            rows = self._conn.execute(
                """
                SELECT * FROM cooling_epochs
                WHERE shift_id = ?
                ORDER BY calibration_epoch ASC
                """,
                (shift_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM cooling_epochs ORDER BY shift_id ASC, calibration_epoch ASC"
            ).fetchall()
        return [
            EpochSnapshot(
                shift_id=str(r["shift_id"]),
                calibration_epoch=int(r["calibration_epoch"]),
                model_weights=_parse_weights(r["model_weights_json"]),
                total_heat_loss_dec=str(r["total_heat_loss_dec"]),
                active_segment_count=int(r["active_segment_count"]),
                status=str(r["status"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    def count_active_holds(self, shift_id: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM blockage_holds WHERE shift_id = ? AND status = 'ACTIVE'",
            (shift_id,),
        ).fetchone()
        return int(row["cnt"]) if row else 0
