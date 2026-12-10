> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Deep-Shaft Coal Mine Ice-Slurry Cooling Pipeline Alignment (`ice-slurry-mine`)

A Python 3.11 standard-library engine for deep-shaft coal mine ice-slurry cooling pipeline segment aggregation, ice-plug outlier quarantine, and shift-invariant along-pipe heat-loss estimation.

## Quickstart

Run the full unit test suite and diagnostic probes directly with Python 3.11 (zero third-party packages required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed in your local environment, you can also run:

```bash
pytest -q
```

Run the built-in CLI diagnostics, throughput benchmark, and parity/fault replay probes:

```bash
PYTHONPATH=src python3 -m ice_slurry_mine.cli demo
PYTHONPATH=src python3 -m ice_slurry_mine.cli bench --items 240 --batches 6
PYTHONPATH=src python3 -m ice_slurry_mine.cli fault-replay
```

Start the local HTTP API server backed by an in-memory or WAL-enabled SQLite database:

```bash
PYTHONPATH=src python3 -m ice_slurry_mine.cli serve --host 127.0.0.1 --port 8080 --db-path /tmp/ice_slurry_mine.sqlite3
```

## Architecture & Domain Modules

The codebase is organized as a strict directed acyclic graph of seven independent domain subpackages under `src/ice_slurry_mine/`:

| Subpackage | Responsibility |
| --- | --- |
| `shaft_pipe_frames` | Causal shift-window cutoff, flush-cycle and padding/sensor-mask exclusion, canonical level-tunnel-segment ordering, and deterministic microbatch slicing. |
| `slurry_enthalpy` | Shifted centered moment computation safe against large baseline offsets, parallel partition moment merging, zero-variance/empty-level guards, and max-shifted thermal weight scaling. |
| `drift_tunnel_sum` | 30-digit `Decimal` canonical pairwise binary-tree folding across mine drift tunnels and exact late-pipe retraction without floating-point residual drift. |
| `pump_loss_accum` | Shift-boundary cooling-loss ridge gradient accumulation in 30-digit `Decimal`, global L2 norm capping, inverse-time shift decay scheduling, and calibration-epoch fencing. |
| `blockage_guard` | Robust median/MAD ice-plug blockage detection, quarantine holds, shard attenuation, overflow/underflow-safe pressure-drop weighting, and stale-epoch rejection. |
| `cooling_ckpt_repo` | SQLite WAL checkpoint ledger (`cooling_epochs`, `pipe_batches`, `blockage_holds`, `shift_totals`) using `BEGIN IMMEDIATE` optimistic concurrency with connection-per-thread isolation, idempotent batch keys, O(1) incremental shift rollups, late retraction, restart-resume decay cursor, and cross-module rollback isolation. |
| `chill_parity_check` | Automated parity probing across single-item, microbatch, full-pass, shuffled, multi-tunnel, and padded topologies, `tracemalloc` O(N) memory linearity verification, and fault replay. |

## HTTP API

The `ThreadingHTTPServer` service exposes JSON endpoints:

- `GET /healthz`: service liveness and route summary.
- `GET /routes`: machine-readable route catalog.
- `POST /api/v1/cooling/commit`: frames, guards, folds, steps, and atomically commits a shift telemetry payload (idempotent by `batch_key`).
- `GET /api/v1/cooling/epochs?shift_id=...`: lists committed and rolled-back calibration epochs.
- `POST /api/v1/cooling/retract`: retracts a previously committed `batch_key` and recomputes shift heat loss.
- `POST /api/v1/cooling/rollback`: rolls back a shift to `target_epoch` and fences downstream accumulators, ledgers, and blockage guards.

See [docs/DESIGN.md](docs/DESIGN.md) and [docs/SPEC.md](docs/SPEC.md) for detailed mathematical invariants and payload schemas.

## Phase-2 Roadmap

Natural extension points left intentionally modular for future iterations:

1. **Multi-level hydraulic head coupling**: extend `slurry_enthalpy` and `pump_loss_accum` to couple vertical shaft static pressure drop with horizontal drift friction coefficients across simultaneous mine levels.
2. **Adaptive thermal-drift drift-rate alerts**: persist rolling shift-to-shift wall-temperature residual trends inside `cooling_ckpt_repo` to detect progressive pipe insulation degradation.
3. **Signed shift checkpoint export**: add deterministic SHA-256 snapshot bundles to `cooling_ckpt_repo` for offline SCADA archival and cross-site reproducibility audits.

## Optional Docker Deployment

Containerized execution is completely optional and uses only the stock `python:3.11-slim` image with no package installations:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18431/healthz
docker compose down
```
