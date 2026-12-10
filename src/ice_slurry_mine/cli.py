"""Command-line interface for demo diagnostics, benchmarking, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence

from ice_slurry_mine.chill_parity_check.service import (
    generate_shift_readings,
    run_fault_replay_suite,
    run_memory_linearity_probe,
    run_topology_parity_probe,
)
from ice_slurry_mine.drift_tunnel_sum.service import build_contributions, fold_tunnel_rollups
from ice_slurry_mine.http_api import create_http_server
from ice_slurry_mine.pipeline import CoolingAlignmentPipeline
from ice_slurry_mine.shaft_pipe_frames.service import filter_and_frame_readings
from ice_slurry_mine.slurry_enthalpy.service import normalize_pipe_slice


def _load_sample_payload(sample_name: str = "level_950m_shift.json") -> Optional[Dict[str, Any]]:
    root = Path(__file__).resolve().parents[2]
    sample_file = root / "sample_data" / sample_name
    if sample_file.is_file():
        return json.loads(sample_file.read_text(encoding="utf-8"))
    return None


def run_demo_command() -> Dict[str, Any]:
    """Run an end-to-end shift alignment diagnostic over sample or synthetic telemetry."""
    sample = _load_sample_payload("level_950m_shift.json")
    pipeline = CoolingAlignmentPipeline(db_path=":memory:")
    try:
        if sample is not None:
            payload = dict(sample)
            payload["batch_key"] = "demo-L950-b1"
            payload["expected_epoch"] = 0
            commit_out = pipeline.commit_shift_payload(payload)
        else:
            readings, policy = generate_shift_readings(count=12)
            commit_out = pipeline.commit_shift_payload(
                {
                    "batch_key": "demo-synth-b1",
                    "shift_id": policy.shift_id,
                    "expected_epoch": 0,
                    "window_start_ts": policy.window_start_ts,
                    "window_cutoff_ts": policy.window_cutoff_ts,
                    "readings": [asdict(r) for r in readings],
                }
            )
        readings, policy = generate_shift_readings(count=18)
        parity = run_topology_parity_probe(readings, policy)
        return {
            "command": "demo",
            "status": "ok",
            "sample_commit": commit_out["receipt"],
            "slice_audit": commit_out["slice_audit"],
            "parity_all_matched": parity.all_matched,
            "parity_max_heat_loss_diff": parity.max_heat_loss_diff,
            "parity_max_weight_diff": parity.max_weight_diff,
            "epochs_committed": len(pipeline.list_epochs()),
        }
    finally:
        pipeline.close()


def run_bench_command(items: int = 240, batches: int = 6) -> Dict[str, Any]:
    """Measure per-batch latency p95, throughput, and peak tracemalloc footprint."""
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive integers")

    latencies_ms: List[float] = []
    tracemalloc.start()
    start_total = time.perf_counter()
    try:
        for b_idx in range(batches):
            readings, policy = generate_shift_readings(count=items, seed=9812 + b_idx)
            t0 = time.perf_counter()
            framed = filter_and_frame_readings(readings, policy)
            summary = normalize_pipe_slice(framed)
            contribs = build_contributions(summary.records)
            _ = fold_tunnel_rollups(policy.shift_id, contribs, calibration_epoch=b_idx + 1)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    elapsed_s = max(time.perf_counter() - start_total, 1e-6)
    total_items = items * batches
    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
    return {
        "command": "bench",
        "items_per_batch": items,
        "batches": batches,
        "total_items": total_items,
        "elapsed_seconds": round(elapsed_s, 4),
        "throughput_items_per_sec": round(total_items / elapsed_s, 2),
        "p95_ms": round(sorted_lat[p95_idx], 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def run_fault_replay_command() -> Dict[str, Any]:
    """Execute topology parity probe, memory linearity check, and fault replay suite."""
    readings, policy = generate_shift_readings(count=24, seed=9812)
    parity = run_topology_parity_probe(readings, policy)
    memory = run_memory_linearity_probe(small_items=100, large_items=400)
    faults = run_fault_replay_suite()
    return {
        "command": "fault-replay",
        "parity": {
            "all_matched": parity.all_matched,
            "max_heat_loss_diff": parity.max_heat_loss_diff,
            "max_weight_diff": parity.max_weight_diff,
            "modes": sorted(parity.outcomes.keys()),
        },
        "memory_linearity": asdict(memory),
        "faults": asdict(faults),
        "overall_ok": (
            parity.all_matched
            and memory.is_linear_bounded
            and faults.all_faults_passed
            and faults.concurrent_multishift_isolated
            and faults.restart_resume_parity
            and faults.empty_batch_decay_stable
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ice-slurry-mine",
        description="Deep-shaft coal mine ice-slurry cooling pipeline alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("demo", help="Run structured JSON diagnostic over mine telemetry")

    bench_p = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and peak memory")
    bench_p.add_argument("--items", type=int, default=240, help="Segments per shift batch")
    bench_p.add_argument("--batches", type=int, default=6, help="Number of shift batches")

    sub.add_parser("fault-replay", help="Run parity, memory linearity, and fault replay probes")

    serve_p = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer REST API")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("ICE_SLURRY_DB_PATH", ":memory:"),
        help="SQLite WAL path (default :memory:)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.subcommand == "demo":
        print(json.dumps(run_demo_command(), indent=2, ensure_ascii=False))
        return 0
    if args.subcommand == "bench":
        print(json.dumps(run_bench_command(items=args.items, batches=args.batches), indent=2))
        return 0
    if args.subcommand == "fault-replay":
        result = run_fault_replay_command()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["overall_ok"] else 1
    if args.subcommand == "serve":
        server, pipeline = create_http_server(
            host=args.host,
            port=args.port,
            db_path=args.db_path,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
