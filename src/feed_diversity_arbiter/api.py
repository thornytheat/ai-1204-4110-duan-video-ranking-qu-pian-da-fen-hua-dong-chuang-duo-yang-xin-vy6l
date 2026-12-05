"""Pure stdlib HTTP JSON API and ThreadingHTTPServer for feed_diversity_arbiter."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any
from urllib.parse import parse_qs, urlparse

from .core import ArbiterError, FeedValidationError, default_config_path
from .exposure_recycle.contracts import ExposureRecycleRequest
from .feed_slate_recorder.contracts import SlateRerankRequest
from .feed_slate_recorder.service import FeedSlateRecorderService

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL journal status"},
    {"method": "GET", "path": "/routes", "summary": "Machine-readable API route catalog"},
    {"method": "POST", "path": "/api/rerank", "summary": "Execute M1-M7 short-video rerank and record slate"},
    {"method": "POST", "path": "/api/trends/update", "summary": "Upsert viral topic half-life windows in SQLite WAL"},
    {"method": "GET", "path": "/api/slates", "summary": "Query persisted feed slate audit history"},
    {"method": "GET", "path": "/api/slates/{slate_id}", "summary": "Fetch full persisted slate detail and items"},
    {"method": "POST", "path": "/api/recycle", "summary": "M8 recycle invalid exposures of a historical slate (idempotent by recycle_id)"},
    {"method": "GET", "path": "/api/recycle/{recycle_id}", "summary": "Fetch verifiable M8 recycle order result and ledger"},
)


def _decode_json_body(body_bytes: bytes) -> dict[str, Any]:
    if not body_bytes or not body_bytes.strip():
        raise FeedValidationError("Request body must be a non-empty JSON object")
    try:
        parsed = json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FeedValidationError(f"Malformed JSON request body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise FeedValidationError("Request JSON root must be an object")
    return parsed


def dispatch_feed_api(
    service: FeedSlateRecorderService,
    method: str,
    raw_path: str,
    body_bytes: bytes = b"",
) -> tuple[int, dict[str, Any]]:
    """Pure HTTP router callable directly in unit tests or via ThreadingHTTPServer."""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    query = parse_qs(parsed.query)
    verb = method.upper()

    try:
        if verb == "GET" and path == "/healthz":
            return 200, {
                "status": "ok",
                "service": "feed_diversity_arbiter",
                "journal_mode": service.db.journal_mode(),
                "slate_size_default": service.default_slate_size,
            }

        if verb == "GET" and path == "/routes":
            return 200, {
                "service": "feed_diversity_arbiter",
                "routes": list(API_ROUTES),
            }

        if verb == "POST" and path == "/api/rerank":
            payload = _decode_json_body(body_bytes)
            if payload.get("initial_trends"):
                service.update_viral_topics(
                    payload["initial_trends"],
                    updated_ts=float(payload.get("request_ts", 0.0)),
                )
            req = SlateRerankRequest.from_payload(payload)
            report = service.rerank_and_record(req)
            return 200, report.to_dict()

        if verb == "POST" and path == "/api/trends/update":
            payload = _decode_json_body(body_bytes)
            topics = payload.get("topics")
            if not isinstance(topics, list):
                raise FeedValidationError("Field 'topics' must be a JSON list")
            updated_ts = float(payload["updated_ts"]) if "updated_ts" in payload else None
            summary = service.update_viral_topics(topics, updated_ts=updated_ts)
            return 200, summary.to_dict()

        if verb == "GET" and path == "/api/slates":
            user_id = query.get("user_id", [None])[0]
            limit_raw = query.get("limit", ["20"])[0]
            try:
                limit = int(limit_raw)
            except ValueError as exc:
                raise FeedValidationError(f"Invalid limit query parameter: {limit_raw}") from exc
            rows = service.list_slates(user_id=user_id, limit=limit)
            return 200, {
                "count": len(rows),
                "slates": [row.to_dict() for row in rows],
            }

        if verb == "GET" and path.startswith("/api/slates/"):
            slate_id = path[len("/api/slates/") :].strip()
            if not slate_id or "/" in slate_id:
                return 404, {"error": "NOT_FOUND", "message": f"Unknown route: {path}"}
            detail = service.get_slate(slate_id)
            if detail is None:
                return 404, {"error": "SLATE_NOT_FOUND", "message": f"Slate not found: {slate_id}"}
            return 200, detail.to_dict()

        if verb == "POST" and path == "/api/recycle":
            payload = _decode_json_body(body_bytes)
            recycle_req = ExposureRecycleRequest.from_payload(payload)
            result = service.recycle_exposures(recycle_req)
            return 200, result.to_dict()

        if verb == "GET" and path.startswith("/api/recycle/"):
            recycle_id = path[len("/api/recycle/") :].strip()
            if not recycle_id or "/" in recycle_id:
                return 404, {"error": "NOT_FOUND", "message": f"Unknown route: {path}"}
            result = service.get_recycle_order(recycle_id)
            if result is None:
                return 404, {
                    "error": "RECYCLE_ORDER_NOT_FOUND",
                    "message": f"Recycle order not found: {recycle_id}",
                }
            return 200, result.to_dict()

        return 404, {"error": "NOT_FOUND", "message": f"Unsupported endpoint: {verb} {path}"}

    except ArbiterError as exc:
        return exc.http_status, exc.to_payload()
    except (KeyError, TypeError, ValueError) as exc:
        return 400, {"error": "BAD_REQUEST", "message": str(exc)}


def create_http_server(
    host: str,
    port: int,
    service: FeedSlateRecorderService,
) -> ThreadingHTTPServer:
    """Build a ThreadingHTTPServer bound to the given FeedSlateRecorderService."""

    class ArbiterRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = dispatch_feed_api(service, method, self.path, body)
            self._send_json(status, payload)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), ArbiterRequestHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run feed_diversity_arbiter HTTP API server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--db-path",
        default=os.environ.get("ARBITER_DB_PATH", "data/feed_arbiter.sqlite3"),
    )
    parser.add_argument(
        "--config-path",
        default=os.environ.get("ARBITER_CONFIG_PATH", str(default_config_path())),
    )
    args = parser.parse_args(argv)
    service = FeedSlateRecorderService.from_paths(args.db_path, args.config_path)
    server = create_http_server(args.host, args.port, service)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
