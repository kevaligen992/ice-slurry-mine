"""Unit tests for HTTP router/handlers, localhost smoke test, and CLI subcommands."""

from __future__ import annotations

from dataclasses import asdict
import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from ice_slurry_mine.chill_parity_check import generate_shift_readings
from ice_slurry_mine.cli import main, run_bench_command, run_demo_command, run_fault_replay_command
from ice_slurry_mine.http_api import CoolingApiRouter, create_http_server
from ice_slurry_mine.pipeline import CoolingAlignmentPipeline


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = CoolingAlignmentPipeline(db_path=":memory:")
        self.router = CoolingApiRouter(self.pipeline)
        readings, policy = generate_shift_readings(count=8, seed=9812)
        self.sample_payload = {
            "batch_key": "api-bk-1",
            "shift_id": policy.shift_id,
            "expected_epoch": 0,
            "microbatch_size": 3,
            "window_start_ts": policy.window_start_ts,
            "window_cutoff_ts": policy.window_cutoff_ts,
            "readings": [asdict(r) for r in readings[:4]],
        }
        self.second_payload = {
            "batch_key": "api-bk-2",
            "shift_id": policy.shift_id,
            "expected_epoch": 1,
            "microbatch_size": 2,
            "window_start_ts": policy.window_start_ts,
            "window_cutoff_ts": policy.window_cutoff_ts,
            "readings": [asdict(r) for r in readings[4:]],
        }

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_catalog(self) -> None:
        status, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/cooling/commit", paths)
        self.assertIn("/api/v1/cooling/epochs", paths)
        self.assertIn("/api/v1/cooling/rollback", paths)
        self.assertIn("/api/v1/cooling/retract", paths)

    def test_http_commit_conflict_retract_and_rollback(self) -> None:
        s1, res1 = self.router.dispatch("POST", "/api/v1/cooling/commit", self.sample_payload)
        self.assertEqual(s1, 200)
        self.assertEqual(res1["receipt"]["calibration_epoch"], 1)

        # Duplicate batch_key is idempotent
        s_dup, res_dup = self.router.dispatch("POST", "/api/v1/cooling/commit", self.sample_payload)
        self.assertEqual(s_dup, 200)
        self.assertTrue(res_dup["receipt"]["idempotent_replay"])

        # Stale expected_epoch returns 409 Conflict
        stale = dict(self.second_payload, batch_key="api-bk-stale", expected_epoch=0)
        s_conf, err_conf = self.router.dispatch("POST", "/api/v1/cooling/commit", stale)
        self.assertEqual(s_conf, 409)
        self.assertEqual(err_conf["code"], "epoch_conflict")

        # Valid second commit
        s2, res2 = self.router.dispatch("POST", "/api/v1/cooling/commit", self.second_payload)
        self.assertEqual(s2, 200)
        self.assertEqual(res2["receipt"]["calibration_epoch"], 2)

        # List epochs
        s_ep, epochs = self.router.dispatch(
            "GET", f"/api/v1/cooling/epochs?shift_id={self.sample_payload['shift_id']}"
        )
        self.assertEqual(s_ep, 200)
        self.assertEqual(epochs["count"], 2)

        # Retract second batch
        s_ret, ret = self.router.dispatch("POST", "/api/v1/cooling/retract", {"batch_key": "api-bk-2"})
        self.assertEqual(s_ret, 200)
        self.assertEqual(ret["new_calibration_epoch"], 3)

        # Rollback to epoch 1 isolates downstream modules
        s_rb, rb = self.router.dispatch(
            "POST",
            "/api/v1/cooling/rollback",
            {"shift_id": self.sample_payload["shift_id"], "target_epoch": 1},
        )
        self.assertEqual(s_rb, 200)
        self.assertEqual(rb["downstream_epochs"]["accumulator"], 1)
        self.assertEqual(rb["downstream_epochs"]["ledger"], 1)
        self.assertEqual(rb["downstream_epochs"]["guard"], 1)

    def test_unknown_route_and_bad_request_return_404_and_400(self) -> None:
        s404, _ = self.router.dispatch("GET", "/nonexistent")
        self.assertEqual(s404, 404)
        s400, _ = self.router.dispatch("POST", "/api/v1/cooling/retract", {})
        self.assertEqual(s400, 400)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, pipe = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipe.close()

    def test_cli_demo_bench_and_fault_replay_commands(self) -> None:
        demo = run_demo_command()
        self.assertEqual(demo["status"], "ok")
        self.assertTrue(demo["parity_all_matched"])

        bench = run_bench_command(items=40, batches=3)
        self.assertEqual(bench["total_items"], 120)
        self.assertGreater(bench["throughput_items_per_sec"], 0.0)
        self.assertGreaterEqual(bench["p95_ms"], 0.0)
        self.assertGreater(bench["peak_memory_kb"], 0.0)

        fault_out = run_fault_replay_command()
        self.assertTrue(fault_out["overall_ok"])

    def test_cli_main_prints_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "demo")


if __name__ == "__main__":
    unittest.main()
