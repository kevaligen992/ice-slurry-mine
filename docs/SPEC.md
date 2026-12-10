# API & Data Specification (`ice-slurry-mine`)

## 1. Telemetry Reading Schema

Each pipe segment reading in `POST /api/v1/cooling/commit` or `sample_data/*.json` uses the following fields:

| Field | Type | Description |
| --- | --- | --- |
| `reading_id` | string | Unique identifier for idempotent deduplication and late retraction. |
| `mine_level_m` | integer | Underground shaft depth in meters (valid default range: `100..2000`). |
| `tunnel_id` | string | Drift or haulage tunnel branch name (e.g. `east-drift-01`). |
| `pipe_segment_id` | string | Physical pipe section identifier (e.g. `seg-950-A01`). |
| `sample_ts` | number | Unix timestamp in seconds; must satisfy `window_start_ts <= sample_ts <= window_cutoff_ts`. |
| `ice_fraction` | number | Slurry ice-packing mass fraction (typical operational range `0.15..0.35`). |
| `wall_delta_t_c` | number | Temperature differential between surrounding rock/pipe wall and slurry (deg C). |
| `mass_flow_kg_s` | number | Slurry mass flow rate (kg/s). |
| `pressure_drop_kpa` | number | Differential pressure drop across segment (kPa). |
| `observed_loss_kw` | number | Measured along-pipe cooling heat loss (kW). |
| `sensor_mask` | integer | Optional; `<= 0` excludes reading with zero contribution (default `1`). |
| `is_flush_cycle` | boolean | Optional; `true` excludes pipe flushing telemetry (default `false`). |
| `is_padding` | boolean | Optional; `true` excludes padded batch slot (default `false`). |

## 2. HTTP Endpoints

### `GET /healthz`
Returns `200 OK`:
```json
{
  "status": "ok",
  "service": "ice-slurry-mine",
  "routes_count": 6
}
```

### `GET /routes`
Returns `200 OK` with the full list of supported HTTP methods and paths.

### `POST /api/v1/cooling/commit`
Request body:
```json
{
  "batch_key": "shift-L950-b1",
  "shift_id": "shift-2026-04-09-L950",
  "expected_epoch": 0,
  "microbatch_size": 3,
  "window_start_ts": 1712620800.0,
  "window_cutoff_ts": 1712624400.0,
  "readings": []
}
```
Responses:
- `200 OK`: returns `receipt`, `slice_audit`, `step`, and `quarantined_holds`. Re-submitting the same `batch_key` returns `receipt.idempotent_replay = true`.
- `409 Conflict`: `expected_epoch` does not match the current active epoch (`code: "epoch_conflict"`).
- `400 Bad Request`: invalid schema, non-finite values, or policy violation (`code: "invalid_request"`).

### `GET /api/v1/cooling/epochs`
Optional query parameter: `?shift_id=<shift_id>`.
Returns `200 OK` with `epochs` list (ordered by `shift_id`, `calibration_epoch`) and `count`.

### `POST /api/v1/cooling/retract`
Request body: `{"batch_key": "shift-L950-b1"}`.
Marks the committed batch as retracted, recomputes exact shift heat loss via 30-digit `Decimal` folding over remaining active batches, bumps `calibration_epoch`, and returns `200 OK`.

### `POST /api/v1/cooling/rollback`
Request body: `{"shift_id": "shift-2026-04-09-L950", "target_epoch": 1}`.
Rolls back epochs, pipe batches, and blockage holds minted after `target_epoch`, synchronizes downstream accumulator/ledger/guard instances to `target_epoch`, and returns `200 OK`.

## 3. SQLite WAL Tables

1. `cooling_epochs(shift_id, calibration_epoch, model_weights_json, total_heat_loss_dec, active_segment_count, status, updated_at, applied_steps)`
2. `pipe_batches(batch_key, shift_id, calibration_epoch, tunnel_id, reading_ids_json, heat_loss_dec, capacity_dec, contributions_json, model_weights_json, active_count, retracted, created_at, step_applied)`
3. `blockage_holds(hold_id, shift_id, calibration_epoch, reading_id, tunnel_id, pipe_segment_id, reason, pressure_drop_kpa, attenuation_factor, status, created_at)`
4. `shift_totals(shift_id, total_heat_loss_dec, total_capacity_dec, active_segment_count, applied_steps, updated_at)` — O(1) incremental rollup used by commit/retraction; repaired by refolding surviving batches on rollback.

`applied_steps` / `step_applied` persist the inverse-time decay cursor so a restarted process resumes the exact same decay rhythm; `contributions_json` persists exact per-segment `Decimal` contributions so restart and rollback rebuild the fold ledger bit-for-bit.

## 4. CLI Subcommands

- `python3 -m ice_slurry_mine.cli demo`: executes sample shift commit and parity probe; prints structured JSON.
- `python3 -m ice_slurry_mine.cli bench --items 240 --batches 6`: prints `throughput_items_per_sec`, `p95_ms`, and `peak_memory_kb`.
- `python3 -m ice_slurry_mine.cli fault-replay`: prints topology parity, `tracemalloc` linearity ratio, multi-shift concurrency isolation, restart-resume parity, empty-batch decay stability, and fault replay pass flags.
- `python3 -m ice_slurry_mine.cli serve --host 127.0.0.1 --port 8080 --db-path :memory:`: runs the HTTP server.

## 5. Phase-2 Specification Notes

Future schema versions may add optional `elevation_head_m` fields to `PipeSegmentReading` and `GET /api/v1/cooling/holds` pagination without breaking existing v1 endpoints.
