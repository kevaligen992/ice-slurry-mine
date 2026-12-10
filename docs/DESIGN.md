# Engineering Design: Deep-Shaft Ice-Slurry Cooling Pipeline Alignment

## 1. Problem Context

Deep coal mines (900m–1200m depth) pump high-ice-packing-fraction ice slurry down vertical shafts and across multiple underground drift tunnels to cool working faces. Along-pipe heat-loss telemetry arrives out of order across tunnel SCADA gateways, occasionally includes flush-cycle readings, masked/padded placeholders, future-skewed timestamps, or extreme pressure surges from localized ice plugs.

Naive floating-point aggregation produces divergent shift totals and drifted cooling-loss model weights whenever chunk sizes, tunnel shard partitions, or arrival orders vary. This engine enforces deterministic numerical alignment across all execution topologies using only Python 3.11 standard library primitives.

## 2. Layered Subpackage DAG

Dependencies flow strictly downward through public package facades (`__init__.py`, `contracts.py`, `service.py`):

```text
chill_parity_check
        |
cooling_ckpt_repo
   /     |     \
pump_loss_accum  blockage_guard
       |          /
drift_tunnel_sum /
       |        /
slurry_enthalpy
       |
shaft_pipe_frames
```

No circular imports exist, and no shared utility grab-bag module is used.

## 3. Numerical Invariance Mechanisms

### 3.1 Causal Windowing and Mask Isolation (`shaft_pipe_frames`)
- Readings with `sample_ts > window_cutoff_ts` or `sample_ts < window_start_ts` are discarded before any statistic or gradient is formed, eliminating future telemetry leakage into the active shift window.
- Flush-cycle records (`is_flush_cycle=True`), padding frames (`is_padding=True`), disabled masks (`sensor_mask <= 0`), and non-finite values are excluded with zero numerical contribution.
- Active readings are sorted by the canonical tuple `(mine_level_m, tunnel_id, pipe_segment_id, sample_ts, reading_id)` prior to deduplication so duplicate IDs resolve identically regardless of shard arrival order.

### 3.2 Shift-Safe Centered Moments and Thermal Scaling (`slurry_enthalpy`)
- Moments (`mean`, `m2`, `variance`, `stddev`) are computed after subtracting a canonical median anchor inside a 30-digit `Decimal` context. This avoids catastrophic cancellation even when baseline offsets exceed `1e9`.
- Disjoint microbatch or per-tunnel partition moments combine via exact parallel moment merging (`merge_moment_stats`), guaranteeing identical standardization across partitioned and full passes.
- Empty slices (`count == 0`) and constant signals (`variance <= variance_floor`) return `is_degenerate=True` and standardized score `0.0`.
- Per-segment thermal weights shift all scaled scores by `max(scaled)` before exponentiation and clamp subnormal exponents below `-700.0` to `0.0`, preventing overflow on extreme spikes and underflow NaNs.

### 3.3 Exact Pairwise Decimal Folding and Retraction (`drift_tunnel_sum`)
- Segment heat-loss and cooling-capacity values are converted to 30-digit `Decimal` values, canonically ordered, and folded through a balanced binary pairwise tree (`pairwise_decimal_sum`).
- Single-item, microbatch, full-pass, shuffled, multi-tunnel, and padded runs yield identical `Decimal` strings down to `1e-18`.
- Late-pipe retraction removes invalidated reading IDs from the canonical contribution set and refolds cleanly without floating-point residual drift.

### 3.4 Shift-Boundary Gradient Accumulation (`pump_loss_accum`)
- Per-segment cooling-loss ridge gradients are accumulated in 30-digit `Decimal` inside `PumpLossAccumulator` across arbitrary microbatch splits.
- Global L2 norm capping (`clip_l2_vector`) and inverse-time shift learning-rate decay execute strictly once at `apply_shift_step`, preserving exact equivalence between microbatch and full-pass weight updates.
- The decay cursor (`step_index`) is a persisted business step counter, not the epoch counter: empty/padded batches and retraction-adjusted epochs do not consume a decay step, so the schedule stays aligned with the number of real weight updates and resumes identically after restart.
- `clone()`/`adopt()` let the pipeline stage a step and publish it only after the ledger commit succeeds.
- Calibration-epoch fencing rejects stale microbatch commits (`StaleEpochError`).

### 3.5 Ice-Plug Quarantine and Safe Pressure Weighting (`blockage_guard`)
- Order-invariant median and scaled MAD thresholds combined with hard pressure-drop and high-ice/low-flow signatures detect localized ice plugs.
- Hard plugs receive `attenuation_factor = 0.0` (quarantined); moderate pressure surges receive configured soft attenuation so a single anomalous branch cannot corrupt global heat-loss model weights.
- Inverse pressure-drop weights shift negative logits by `max(logits)` before exponentiation, ensuring numerical stability even for `1e4` or `-1e4` kPa anomalies.

### 3.6 SQLite WAL Optimistic Concurrency and Rollback Isolation (`cooling_ckpt_repo`)
- Writes execute inside explicit `BEGIN IMMEDIATE` transactions with `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, and `PRAGMA busy_timeout=5000`.
- Concurrency is **connection-per-thread**: a shared `sqlite3` connection is never handed to two threads (a single connection with `check_same_thread=False` interleaves `BEGIN IMMEDIATE` and raises `cannot start a transaction within a transaction`). File-backed ledgers open one WAL connection per thread; `:memory:` ledgers share one connection under a repository lock.
- Duplicate `batch_key` commits return idempotent replays without double counting.
- Mismatched `expected_epoch` raises `EpochConflictError` (HTTP 409). Concurrent writers on the *same* shift serialize on the WAL write lock; exactly one wins each epoch and the rest observe the conflict, while writers on *different* shifts never contend on in-memory state.
- `rollback_to_epoch` atomically invalidates post-target epochs, batches, and blockage holds, and synchronously resets downstream `PumpLossAccumulator`, `DriftTunnelLedger`, and `BlockageGuardArbiter` so stale uncommitted microbatch buffers cannot leak across rollbacks.

### 3.7 Per-Shift Isolation, Staged Publish, and Restart Resume (`pipeline`)
- Each `shift_id` owns an independent runtime bundle (accumulator, ledger, guard) behind its own lock, so multi-level shift concurrency shares only the SQLite write step — no shared mutable ledger state can interleave.
- Commits are **staged then published**: framing, guard assessment, microbatch accumulation, folding, and the gradient step run on *clones*; the ledger transaction commits first; only then is the committed bundle adopted. A failed or fenced commit therefore leaves live weights, decay cursor, and ledger content untouched.
- The ledger persists, per batch, the exact per-segment `Decimal` contributions, the total cooling capacity, and the applied decay-step count. On first use of a shift after a restart the runtime is rehydrated from the committed head (weights, `applied_steps`, folded contributions, active holds), so the inverse-time decay rhythm and heat-loss totals resume bit-for-bit instead of resetting to step 0. If the process crashed after commit but before publish, the staged clone catches up to the ledger head first.

### 3.8 O(1) Incremental Shift Rollups (`shift_totals`)
- A `shift_totals` rollup row keeps the active heat-loss total, capacity total, active count, and applied-step cursor. Commit adds a batch, retraction subtracts it, and rollback repairs the rollup by refolding only the *surviving* batches. Per-commit and per-retraction work is therefore independent of the number of previously committed batches; only a rollback performs a bounded refold.
- Late retraction and rollback totals remain exactly equal to a 30-digit `Decimal` `pairwise_decimal_sum` over the surviving segments, verified by the retraction/rollback parity probes.
- Empty/padded batches contribute zero segments and **do not consume a decay step** or shift weights, so interleaved empty numbers cannot desynchronise the decay schedule from business steps.


## 4. Phase-2 Extension Opportunities

1. **Multi-level hydraulic coupling**: introduce elevation-dependent Joule-Thomson warming terms in `slurry_enthalpy` while keeping canonical level sorting intact.
2. **Streaming SCADA replay bridge**: attach a read-only NDJSON file tailer above `CoolingAlignmentPipeline` for replaying archived mine historian dumps.
3. **Deterministic checkpoint checksums**: append chained SHA-256 epoch digests to `cooling_epochs` for tamper-evident audit exports.
