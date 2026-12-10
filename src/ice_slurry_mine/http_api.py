"""Stdlib ThreadingHTTPServer REST API for ice-slurry cooling alignment."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from ice_slurry_mine.blockage_guard.contracts import BlockageGuardError
from ice_slurry_mine.cooling_ckpt_repo.contracts import CoolingCkptError, EpochConflictError
from ice_slurry_mine.drift_tunnel_sum.contracts import DriftSumError
from ice_slurry_mine.pipeline import CoolingAlignmentPipeline
from ice_slurry_mine.pump_loss_accum.contracts import PumpLossAccumError
from ice_slurry_mine.shaft_pipe_frames.contracts import PipeFrameError
from ice_slurry_mine.slurry_enthalpy.contracts import EnthalpyError

ROUTE_TABLE = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and service metadata"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route catalog"},
    {"method": "POST", "path": "/api/v1/cooling/commit", "summary": "Commit shift pipe telemetry batch"},
    {"method": "GET", "path": "/api/v1/cooling/epochs", "summary": "List committed/rolled-back epochs"},
    {"method": "POST", "path": "/api/v1/cooling/rollback", "summary": "Roll back shift to earlier epoch"},
    {"method": "POST", "path": "/api/v1/cooling/retract", "summary": "Retract late-invalidated pipe batch"},
)


class CoolingApiRouter:
    """Transport-agnostic JSON request dispatcher backed by CoolingAlignmentPipeline."""

    def __init__(self, pipeline: CoolingAlignmentPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "ice-slurry-mine",
                    "routes_count": len(ROUTE_TABLE),
                }
            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTE_TABLE)}
            if verb == "GET" and path == "/api/v1/cooling/epochs":
                shift_id = query.get("shift_id", [None])[0]
                epochs = self._pipeline.list_epochs(shift_id=shift_id)
                return HTTPStatus.OK, {"epochs": epochs, "count": len(epochs)}
            if verb == "POST" and path == "/api/v1/cooling/commit":
                if not isinstance(body, dict):
                    return HTTPStatus.BAD_REQUEST, {"error": "JSON object body required"}
                result = self._pipeline.commit_shift_payload(body)
                return HTTPStatus.OK, result
            if verb == "POST" and path == "/api/v1/cooling/rollback":
                if not isinstance(body, dict) or "shift_id" not in body or "target_epoch" not in body:
                    return HTTPStatus.BAD_REQUEST, {
                        "error": "shift_id and target_epoch are required"
                    }
                result = self._pipeline.rollback_shift(
                    shift_id=str(body["shift_id"]),
                    target_epoch=int(body["target_epoch"]),
                )
                return HTTPStatus.OK, result
            if verb == "POST" and path == "/api/v1/cooling/retract":
                if not isinstance(body, dict) or "batch_key" not in body:
                    return HTTPStatus.BAD_REQUEST, {"error": "batch_key is required"}
                result = self._pipeline.retract_batch(batch_key=str(body["batch_key"]))
                return HTTPStatus.OK, result
            return HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {verb} {path}"}
        except EpochConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "epoch_conflict"}
        except (
            PipeFrameError,
            EnthalpyError,
            DriftSumError,
            PumpLossAccumError,
            BlockageGuardError,
            CoolingCkptError,
            KeyError,
            ValueError,
            TypeError,
        ) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "invalid_request"}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
) -> Tuple[ThreadingHTTPServer, CoolingAlignmentPipeline]:
    """Build a ThreadingHTTPServer bound to a CoolingAlignmentPipeline instance."""
    pipeline = CoolingAlignmentPipeline(db_path=db_path)
    router = CoolingApiRouter(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status_code, payload = router.dispatch("GET", self.path, None)
            self._send_json(status_code, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed_body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Malformed JSON: {exc}"})
                return
            status_code, payload = router.dispatch("POST", self.path, parsed_body)
            self._send_json(status_code, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, pipeline
