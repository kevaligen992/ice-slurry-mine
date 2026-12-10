"""SQLite WAL repository for shift epochs, idempotent pipe batches, and blockage holds.

Concurrency model
-----------------
The in-memory ``sqlite3`` connection is *not* safe to share between threads even
with ``check_same_thread=False``: concurrent ``BEGIN IMMEDIATE`` calls raise
``cannot start a transaction within a transaction`` and interleave cursors on
the shared ledger.  Each repository therefore keeps one connection **per
thread** (``threading.local``), relying on SQLite's own WAL write lock plus
``busy_timeout`` to serialise cross-thread writers safely.

Scale model
-----------
Shift totals are maintained **incrementally** through the ``shift_totals``
rollup table instead of re-folding every active batch on each write, so commit,
retraction, and rollback are O(1) in the number of previously committed
batches.  The inverse-time decay cursor (``applied_steps``) is persisted per
epoch so a restarted process resumes the exact same decay rhythm.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
import json
import sqlite3
import threading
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
from ice_slurry_mine.drift_tunnel_sum.service import (
    DECIMAL_PRECISION,
    DriftTunnelLedger,
    pairwise_decimal_sum,
)
from ice_slurry_mine.pump_loss_accum.service import DEFAULT_WEIGHTS, PumpLossAccumulator

_QUANT = Decimal("1e-18")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cooling_epochs (
    shift_id TEXT NOT NULL,
    calibration_epoch INTEGER NOT NULL,
    model_weights_json TEXT NOT NULL,
    total_heat_loss_dec TEXT NOT NULL,
    active_segment_count INTEGER NOT NULL,
    status TEXT NOT NULL,
    updated_at REAL NOT NULL,
    applied_steps INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (shift_id, calibration_epoch)
);

CREATE TABLE IF NOT EXISTS pipe_batches (
    batch_key TEXT PRIMARY KEY,
    shift_id TEXT NOT NULL,
    calibration_epoch INTEGER NOT NULL,
    tunnel_id TEXT NOT NULL,
    reading_ids_json TEXT NOT NULL,
    heat_loss_dec TEXT NOT NULL,
    capacity_dec TEXT NOT NULL DEFAULT '0',
    contributions_json TEXT NOT NULL DEFAULT '[]',
    model_weights_json TEXT NOT NULL,
    active_count INTEGER NOT NULL,
    retracted INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    step_applied INTEGER NOT NULL DEFAULT 0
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

CREATE TABLE IF NOT EXISTS shift_totals (
    shift_id TEXT PRIMARY KEY,
    total_heat_loss_dec TEXT NOT NULL,
    total_capacity_dec TEXT NOT NULL,
    active_segment_count INTEGER NOT NULL,
    applied_steps INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
"""

# Columns added after the original schema shipped; created lazily for existing
# WAL files so upgrades never require a destructive migration.
_MIGRATIONS = (
    ("cooling_epochs", "applied_steps", "INTEGER NOT NULL DEFAULT 0"),
    ("pipe_batches", "step_applied", "INTEGER NOT NULL DEFAULT 0"),
    ("pipe_batches", "capacity_dec", "TEXT NOT NULL DEFAULT '0'"),
    ("pipe_batches", "contributions_json", "TEXT NOT NULL DEFAULT '[]'"),
)


def _parse_weights(raw_json: str) -> Tuple[float, float, float, float]:
    vals = json.loads(raw_json)
    return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))


def _dec(value: str) -> Decimal:
    try:
        return Decimal(value)
    except Exception as exc:  # pragma: no cover - defensive
        raise CoolingCkptError(f"Invalid Decimal value: {value!r}") from exc


def _fmt(value: Decimal) -> str:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        return format(value.quantize(_QUANT), "f")


def _serialize_contributions(contribs) -> str:
    payload = [
        {
            "reading_id": c.reading_id,
            "mine_level_m": int(c.mine_level_m),
            "tunnel_id": c.tunnel_id,
            "pipe_segment_id": c.pipe_segment_id,
            "heat_loss_dec": format(c.heat_loss_dec, "f"),
            "capacity_dec": format(c.capacity_dec, "f"),
            "attenuation_factor": format(c.attenuation_factor, "f"),
        }
        for c in contribs
    ]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _deserialize_contributions(raw: str):
    from ice_slurry_mine.drift_tunnel_sum.contracts import SegmentContribution

    items = json.loads(raw) if raw else []
    rebuilt = []
    for item in items:
        rebuilt.append(
            SegmentContribution(
                reading_id=str(item["reading_id"]),
                mine_level_m=int(item["mine_level_m"]),
                tunnel_id=str(item["tunnel_id"]),
                pipe_segment_id=str(item["pipe_segment_id"]),
                heat_loss_dec=_dec(item["heat_loss_dec"]),
                capacity_dec=_dec(item["capacity_dec"]),
                attenuation_factor=_dec(item.get("attenuation_factor", "1")),
            )
        )
    return rebuilt


class CoolingCheckpointRepo:
    """SQLite WAL checkpoint ledger with per-thread connections and O(1) shift rollups."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        # For :memory: databases every connection is private, so the ledger must
        # share a single connection; a process-wide lock guards it.  File-backed
        # ledgers use one connection per thread and rely on SQLite WAL locking.
        self._is_memory = db_path == ":memory:"
        self._local = threading.local()
        self._connections: List[sqlite3.Connection] = []
        self._lock = threading.RLock()
        self._closed = False

        bootstrap = self._connect()
        bootstrap.executescript(_SCHEMA_SQL)
        self._apply_migrations(bootstrap)
        if self._is_memory:
            # A private :memory: database exists only on its creating connection,
            # so every thread shares this one connection and the repository lock
            # serialises all access to it.
            self._shared = bootstrap
        else:
            self._shared = None
            bootstrap.execute("PRAGMA journal_mode=WAL;")

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path,
            isolation_level=None,
            check_same_thread=False,
            timeout=5.0,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        self._connections.append(conn)
        return conn

    def _apply_migrations(self, conn: sqlite3.Connection) -> None:
        for table, column, decl in _MIGRATIONS:
            existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    def _conn(self) -> sqlite3.Connection:
        """Return the connection to use for the calling thread."""
        if self._shared is not None:
            return self._shared
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._connect()
            self._local.conn = conn
        return conn

    def close(self) -> None:
        """Close every connection opened by this repository instance."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for conn in self._connections:
                try:
                    conn.close()
                except sqlite3.Error:  # pragma: no cover - defensive
                    pass
            self._connections.clear()

    def _write_lock(self):
        """Serialise writers sharing a single in-memory connection."""
        return self._lock if self._is_memory else _null_context()

    # ------------------------------------------------------------------
    # Internal read helpers (caller must hold a transaction)
    # ------------------------------------------------------------------
    def _active_epoch_row(self, conn: sqlite3.Connection, shift_id: str) -> Optional[sqlite3.Row]:
        return conn.execute(
            """
            SELECT * FROM cooling_epochs
            WHERE shift_id = ? AND status = 'COMMITTED'
            ORDER BY calibration_epoch DESC
            LIMIT 1
            """,
            (shift_id,),
        ).fetchone()

    def _totals_row(self, conn: sqlite3.Connection, shift_id: str) -> Optional[sqlite3.Row]:
        return conn.execute(
            "SELECT * FROM shift_totals WHERE shift_id = ?",
            (shift_id,),
        ).fetchone()

    def _current_epoch(self, conn: sqlite3.Connection, shift_id: str) -> int:
        row = self._active_epoch_row(conn, shift_id)
        return int(row["calibration_epoch"]) if row else 0

    def _applied_steps(self, conn: sqlite3.Connection, shift_id: str) -> int:
        row = self._active_epoch_row(conn, shift_id)
        if row is not None:
            return int(row["applied_steps"])
        totals = self._totals_row(conn, shift_id)
        return int(totals["applied_steps"]) if totals else 0

    def _load_totals(self, conn: sqlite3.Connection, shift_id: str) -> Tuple[Decimal, Decimal, int]:
        row = self._totals_row(conn, shift_id)
        if row is None:
            return Decimal("0"), Decimal("0"), 0
        return (
            _dec(str(row["total_heat_loss_dec"])),
            _dec(str(row["total_capacity_dec"])),
            int(row["active_segment_count"]),
        )

    def _write_totals(
        self,
        conn: sqlite3.Connection,
        shift_id: str,
        loss: Decimal,
        capacity: Decimal,
        count: int,
        applied_steps: int,
        now: float,
    ) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO shift_totals (
                shift_id, total_heat_loss_dec, total_capacity_dec,
                active_segment_count, applied_steps, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (shift_id, _fmt(loss), _fmt(capacity), int(count), int(applied_steps), now),
        )

    def _rebuild_totals(self, conn: sqlite3.Connection, shift_id: str, now: float) -> Tuple[Decimal, Decimal, int]:
        """Recompute the rollup exactly from active batches (retraction/rollback repair)."""
        rows = conn.execute(
            """
            SELECT heat_loss_dec, capacity_dec, active_count
            FROM pipe_batches
            WHERE shift_id = ? AND retracted = 0
            ORDER BY batch_key ASC
            """,
            (shift_id,),
        ).fetchall()
        loss = pairwise_decimal_sum([_dec(str(r["heat_loss_dec"])) for r in rows])
        capacity = pairwise_decimal_sum([_dec(str(r["capacity_dec"])) for r in rows])
        count = sum(int(r["active_count"]) for r in rows)
        applied = int(conn.execute(
            "SELECT COUNT(*) AS c FROM pipe_batches WHERE shift_id = ? AND retracted = 0 AND step_applied = 1",
            (shift_id,),
        ).fetchone()["c"])
        self._write_totals(conn, shift_id, loss, capacity, count, applied, now)
        return loss, capacity, count

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def commit_batch(self, cmd: BatchCommitCommand) -> CommitReceipt:
        """Atomically commit a pipe batch with idempotent replay and optimistic epoch guard."""
        if not cmd.batch_key.strip() or not cmd.shift_id.strip():
            raise CoolingCkptError("batch_key and shift_id must be non-empty")
        if not cmd.heat_loss_dec.strip():
            raise CoolingCkptError("heat_loss_dec must be a non-empty Decimal string")
        # Validate the Decimal payload before touching the ledger.
        contributed_loss = _dec(cmd.heat_loss_dec)
        capacity = _dec(cmd.capacity_dec) if cmd.capacity_dec is not None else Decimal("0")

        conn = self._conn()
        now = time.time()
        step_applied = 1 if int(cmd.active_count) > 0 else 0
        with self._write_lock():
            conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = conn.execute(
                    "SELECT * FROM pipe_batches WHERE batch_key = ?",
                    (cmd.batch_key,),
                ).fetchone()
                if existing is not None:
                    latest = self._active_epoch_row(conn, str(existing["shift_id"]))
                    epoch_num = int(latest["calibration_epoch"]) if latest else int(existing["calibration_epoch"])
                    total_dec = str(latest["total_heat_loss_dec"]) if latest else str(existing["heat_loss_dec"])
                    active_cnt = int(latest["active_segment_count"]) if latest else int(existing["active_count"])
                    weights = _parse_weights(latest["model_weights_json"]) if latest else _parse_weights(existing["model_weights_json"])
                    conn.execute("COMMIT;")
                    return CommitReceipt(
                        batch_key=cmd.batch_key,
                        shift_id=str(existing["shift_id"]),
                        calibration_epoch=epoch_num,
                        total_heat_loss_dec=total_dec,
                        active_segment_count=active_cnt,
                        model_weights=weights,
                        idempotent_replay=True,
                        holds_recorded=0,
                        applied_steps=int(latest["applied_steps"]) if latest else 0,
                    )

                current_epoch = self._current_epoch(conn, cmd.shift_id)
                if cmd.expected_epoch != current_epoch:
                    raise EpochConflictError(
                        f"Optimistic lock mismatch for {cmd.shift_id}: "
                        f"expected epoch {cmd.expected_epoch}, active is {current_epoch}"
                    )

                next_epoch = current_epoch + 1
                weights_json = json.dumps(list(cmd.model_weights))
                conn.execute(
                    """
                    INSERT INTO pipe_batches (
                        batch_key, shift_id, calibration_epoch, tunnel_id,
                        reading_ids_json, heat_loss_dec, capacity_dec,
                        contributions_json, model_weights_json,
                        active_count, retracted, created_at, step_applied
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        cmd.batch_key,
                        cmd.shift_id,
                        next_epoch,
                        cmd.tunnel_id,
                        json.dumps(list(cmd.reading_ids)),
                        format(contributed_loss, "f"),
                        format(capacity, "f"),
                        _serialize_contributions(cmd.contributions),
                        weights_json,
                        int(cmd.active_count),
                        now,
                        step_applied,
                    ),
                )

                holds_recorded = 0
                for hold in cmd.holds:
                    conn.execute(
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

                loss, cap, count = self._load_totals(conn, cmd.shift_id)
                if cmd.applied_steps is not None:
                    applied = int(cmd.applied_steps)
                else:
                    applied = self._applied_steps(conn, cmd.shift_id) + step_applied
                loss = loss + contributed_loss
                cap = cap + capacity
                count = count + int(cmd.active_count)
                self._write_totals(conn, cmd.shift_id, loss, cap, count, applied, now)

                total_dec = _fmt(loss)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO cooling_epochs (
                        shift_id, calibration_epoch, model_weights_json,
                        total_heat_loss_dec, active_segment_count, status,
                        updated_at, applied_steps
                    ) VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?)
                    """,
                    (cmd.shift_id, next_epoch, weights_json, total_dec, count, now, applied),
                )
                conn.execute("COMMIT;")
                return CommitReceipt(
                    batch_key=cmd.batch_key,
                    shift_id=cmd.shift_id,
                    calibration_epoch=next_epoch,
                    total_heat_loss_dec=total_dec,
                    active_segment_count=count,
                    model_weights=cmd.model_weights,
                    idempotent_replay=False,
                    holds_recorded=holds_recorded,
                    applied_steps=applied,
                )
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def retract_batch(self, batch_key: str) -> RetractionReceipt:
        """Retract a committed pipe batch and recompute exact shift heat loss."""
        conn = self._conn()
        now = time.time()
        with self._write_lock():
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    "SELECT * FROM pipe_batches WHERE batch_key = ?",
                    (batch_key,),
                ).fetchone()
                if row is None:
                    raise CoolingCkptError(f"Unknown batch_key: {batch_key}")

                shift_id = str(row["shift_id"])
                current = self._active_epoch_row(conn, shift_id)
                current_epoch = int(current["calibration_epoch"]) if current else int(row["calibration_epoch"])
                if int(row["retracted"]) == 1:
                    loss, _cap, count = self._load_totals(conn, shift_id)
                    conn.execute("COMMIT;")
                    return RetractionReceipt(
                        batch_key=batch_key,
                        shift_id=shift_id,
                        new_calibration_epoch=current_epoch,
                        recomputed_heat_loss_dec=_fmt(loss),
                        active_segment_count=count,
                        already_retracted=True,
                    )

                conn.execute(
                    "UPDATE pipe_batches SET retracted = 1 WHERE batch_key = ?",
                    (batch_key,),
                )
                next_epoch = current_epoch + 1
                loss, _cap, count = self._load_totals(conn, shift_id)
                loss = loss - _dec(str(row["heat_loss_dec"]))
                count = count - int(row["active_count"])
                applied = max(0, self._applied_steps(conn, shift_id) - int(row["step_applied"]))
                self._write_totals(conn, shift_id, loss, _cap, count, applied, now)
                total_dec = _fmt(loss)
                weights_json = current["model_weights_json"] if current else json.dumps(list(DEFAULT_WEIGHTS))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO cooling_epochs (
                        shift_id, calibration_epoch, model_weights_json,
                        total_heat_loss_dec, active_segment_count, status,
                        updated_at, applied_steps
                    ) VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?)
                    """,
                    (shift_id, next_epoch, weights_json, total_dec, count, now, applied),
                )
                conn.execute("COMMIT;")
                return RetractionReceipt(
                    batch_key=batch_key,
                    shift_id=shift_id,
                    new_calibration_epoch=next_epoch,
                    recomputed_heat_loss_dec=total_dec,
                    active_segment_count=count,
                    already_retracted=False,
                    applied_steps=applied,
                )
            except Exception:
                conn.execute("ROLLBACK;")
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

        conn = self._conn()
        now = time.time()
        with self._write_lock():
            conn.execute("BEGIN IMMEDIATE;")
            try:
                current = self._active_epoch_row(conn, shift_id)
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
                    restored_applied = 0
                else:
                    target_row = conn.execute(
                        "SELECT * FROM cooling_epochs WHERE shift_id = ? AND calibration_epoch = ?",
                        (shift_id, target_epoch),
                    ).fetchone()
                    if target_row is None:
                        raise CoolingCkptError(f"Target epoch {target_epoch} not found for shift {shift_id}")
                    restored_weights = _parse_weights(target_row["model_weights_json"])
                    restored_loss = str(target_row["total_heat_loss_dec"])
                    restored_applied = int(target_row["applied_steps"])

                conn.execute(
                    """
                    UPDATE cooling_epochs
                    SET status = 'ROLLED_BACK'
                    WHERE shift_id = ? AND calibration_epoch > ?
                    """,
                    (shift_id, target_epoch),
                )
                cur_batches = conn.execute(
                    """
                    UPDATE pipe_batches
                    SET retracted = 1
                    WHERE shift_id = ? AND calibration_epoch > ? AND retracted = 0
                    """,
                    (shift_id, target_epoch),
                )
                cur_holds = conn.execute(
                    """
                    UPDATE blockage_holds
                    SET status = 'ROLLED_BACK'
                    WHERE shift_id = ? AND calibration_epoch > ? AND status = 'ACTIVE'
                    """,
                    (shift_id, target_epoch),
                )
                # Repair the incremental rollup from the surviving batches so the
                # ledger total stays exact after any mix of retractions/rollbacks.
                loss, _cap, count = self._rebuild_totals(conn, shift_id, now)
                conn.execute(
                    "UPDATE shift_totals SET applied_steps = ? WHERE shift_id = ?",
                    (restored_applied, shift_id),
                )
                if target_epoch > 0:
                    # The surviving head row must reflect the repaired rollup; a
                    # pre-retraction total would otherwise leak back into the head.
                    conn.execute(
                        """
                        UPDATE cooling_epochs
                        SET total_heat_loss_dec = ?, active_segment_count = ?,
                            applied_steps = ?, updated_at = ?
                        WHERE shift_id = ? AND calibration_epoch = ?
                        """,
                        (_fmt(loss), count, restored_applied, now, shift_id, target_epoch),
                    )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        # Synchronize downstream runtime modules so stale microbatch state cannot leak.
        if accumulator is not None:
            accumulator.rollback_to_epoch(
                target_epoch, restored_weights, restored_step_index=restored_applied
            )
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
            restored_applied_steps=restored_applied,
        )

    def list_epochs(self, shift_id: Optional[str] = None) -> List[EpochSnapshot]:
        """Return committed and rolled-back epoch snapshots in deterministic order."""
        conn = self._conn()
        with self._write_lock():
            if shift_id:
                rows = conn.execute(
                    """
                    SELECT * FROM cooling_epochs
                    WHERE shift_id = ?
                    ORDER BY calibration_epoch ASC
                    """,
                    (shift_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM cooling_epochs ORDER BY shift_id ASC, calibration_epoch ASC"
                ).fetchall()
            snapshots = [
                EpochSnapshot(
                    shift_id=str(r["shift_id"]),
                    calibration_epoch=int(r["calibration_epoch"]),
                    model_weights=_parse_weights(r["model_weights_json"]),
                    total_heat_loss_dec=str(r["total_heat_loss_dec"]),
                    active_segment_count=int(r["active_segment_count"]),
                    status=str(r["status"]),
                    updated_at=float(r["updated_at"]),
                    applied_steps=int(r["applied_steps"]),
                )
                for r in rows
            ]
        return snapshots

    def active_contributions(self, shift_id: str):
        """Return the exact Decimal contributions of all active batches.

        Used to rebuild the in-memory fold ledger after a restart or rollback
        without replaying the original telemetry window.
        """
        conn = self._conn()
        with self._write_lock():
            rows = conn.execute(
                """
                SELECT contributions_json, reading_ids_json, tunnel_id, heat_loss_dec
                FROM pipe_batches
                WHERE shift_id = ? AND retracted = 0
                ORDER BY batch_key ASC
                """,
                (shift_id,),
            ).fetchall()
            rebuilt = []
            for row in rows:
                stored = _deserialize_contributions(str(row["contributions_json"]))
                if stored:
                    rebuilt.extend(stored)
                    continue
                # Legacy batches persisted before per-segment contributions existed:
                # split the batch total evenly so the fold total stays exact.
                ids = json.loads(str(row["reading_ids_json"]))
                if not ids:
                    continue
                per_item = _dec(str(row["heat_loss_dec"])) / Decimal(len(ids))
                from ice_slurry_mine.drift_tunnel_sum.contracts import SegmentContribution

                for rid in ids:
                    rebuilt.append(
                        SegmentContribution(
                            reading_id=str(rid),
                            mine_level_m=0,
                            tunnel_id=str(row["tunnel_id"]),
                            pipe_segment_id="",
                            heat_loss_dec=per_item,
                            capacity_dec=Decimal("0"),
                        )
                    )
        return rebuilt

    def active_holds(self, shift_id: str):
        """Return blockage holds still marked ACTIVE for restart/rollback recovery."""
        from ice_slurry_mine.blockage_guard.contracts import QuarantinedPipeHold

        conn = self._conn()
        with self._write_lock():
            rows = conn.execute(
                """
                SELECT * FROM blockage_holds
                WHERE shift_id = ? AND status = 'ACTIVE'
                ORDER BY calibration_epoch ASC, hold_id ASC
                """,
                (shift_id,),
            ).fetchall()
            holds = [
                QuarantinedPipeHold(
                    hold_id=str(r["hold_id"]),
                    shift_id=str(r["shift_id"]),
                    calibration_epoch=int(r["calibration_epoch"]),
                    reading_id=str(r["reading_id"]),
                    tunnel_id=str(r["tunnel_id"]),
                    pipe_segment_id=str(r["pipe_segment_id"]),
                    reason=str(r["reason"]),
                    pressure_drop_kpa=float(r["pressure_drop_kpa"]),
                    attenuation_factor=float(r["attenuation_factor"]),
                )
                for r in rows
            ]
        return holds

    def batch_exists(self, batch_key: str) -> bool:
        """Return whether a batch has already been committed (idempotent replay key)."""
        conn = self._conn()
        with self._write_lock():
            row = conn.execute(
                "SELECT 1 FROM pipe_batches WHERE batch_key = ? LIMIT 1",
                (batch_key,),
            ).fetchone()
            return row is not None

    def active_head(self, shift_id: str) -> Optional[EpochSnapshot]:
        """Return the latest committed epoch (restart-resume anchor) or None."""
        conn = self._conn()
        with self._write_lock():
            row = self._active_epoch_row(conn, shift_id)
            if row is None:
                return None
            return EpochSnapshot(
                shift_id=str(row["shift_id"]),
                calibration_epoch=int(row["calibration_epoch"]),
                model_weights=_parse_weights(row["model_weights_json"]),
                total_heat_loss_dec=str(row["total_heat_loss_dec"]),
                active_segment_count=int(row["active_segment_count"]),
                status=str(row["status"]),
                updated_at=float(row["updated_at"]),
                applied_steps=int(row["applied_steps"]),
            )

    def count_active_holds(self, shift_id: str) -> int:
        conn = self._conn()
        with self._write_lock():
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM blockage_holds WHERE shift_id = ? AND status = 'ACTIVE'",
                (shift_id,),
            ).fetchone()
            return int(row["cnt"]) if row else 0


class _null_context:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None
