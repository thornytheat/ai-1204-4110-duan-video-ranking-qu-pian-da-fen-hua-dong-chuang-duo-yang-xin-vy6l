"""End-to-end tests covering CLI subcommands, pure HTTP dispatcher, and live HTTP server."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from feed_diversity_arbiter.api import create_http_server, dispatch_feed_api
from feed_diversity_arbiter.cli import main as cli_main
from feed_diversity_arbiter.feed_slate_recorder import FeedSlateRecorderService


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestEndToEndArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "e2e.sqlite3"
        self.service = FeedSlateRecorderService.from_paths(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_demo_returns_zero_and_valid_json(self) -> None:
        """CLI demo executes end-to-end pipeline and emits valid JSON with WAL mode."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(payload["journal_mode"], "wal")
        self.assertEqual(payload["persisted_history_count"], 2)
        self.assertGreaterEqual(payload["first_slate"]["debias_summary"]["total_leaked_events_dropped"], 1)

    def test_cli_degraded_verifies_extreme_logits_padding_spam_and_empty(self) -> None:
        """CLI degraded succeeds across TRAP-31, TRAP-53, author spam, and TRAP-43 edge cases."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["degraded"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "degraded")
        self.assertTrue(payload["padding_invariance_check"]["invariant"])
        self.assertEqual(payload["zero_positive_result"]["metrics"]["metric_status"], "zero_positive")
        self.assertEqual(payload["empty_pool_result"]["metrics"]["metric_status"], "empty_pool")

    def test_cli_decay_update_rerank_and_history_with_shared_db(self) -> None:
        """CLI subcommands decay-update -> rerank -> history share persistent SQLite WAL state."""
        trends_file = _repo_root() / "sample_data" / "trend_lifecycle_updates.json"
        cands_file = _repo_root() / "sample_data" / "short_video_candidates.json"
        snap_file = Path(self._tmp.name) / "cli_snap.json"

        out1, out2, out3 = io.StringIO(), io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out1):
            c1 = cli_main(["--db-path", str(self.db_path), "decay-update", "--input", str(trends_file)])
        with contextlib.redirect_stdout(out2):
            c2 = cli_main(
                [
                    "--db-path",
                    str(self.db_path),
                    "rerank",
                    "--input",
                    str(cands_file),
                    "--snapshot",
                    str(snap_file),
                ]
            )
        with contextlib.redirect_stdout(out3):
            c3 = cli_main(["--db-path", str(self.db_path), "history", "--limit", "5"])

        self.assertEqual((c1, c2, c3), (0, 0, 0))
        self.assertEqual(json.loads(out1.getvalue())["upserted_count"], 4)
        self.assertTrue(snap_file.is_file())
        hist = json.loads(out3.getvalue())
        self.assertEqual(hist["count"], 1)

    def test_dispatch_feed_api_full_lifecycle(self) -> None:
        """Pure HTTP dispatcher handles /healthz, /routes, /api/trends/update, /api/rerank, /api/slates."""
        st_h, body_h = dispatch_feed_api(self.service, "GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["journal_mode"], "wal")

        st_r, body_r = dispatch_feed_api(self.service, "GET", "/routes")
        self.assertEqual(st_r, 200)
        self.assertGreaterEqual(len(body_r["routes"]), 5)

        trends_bytes = (_repo_root() / "sample_data" / "trend_lifecycle_updates.json").read_bytes()
        st_t, body_t = dispatch_feed_api(self.service, "POST", "/api/trends/update", trends_bytes)
        self.assertEqual(st_t, 200)
        self.assertEqual(body_t["upserted_count"], 4)

        cand_bytes = (_repo_root() / "sample_data" / "short_video_candidates.json").read_bytes()
        st_rr, body_rr = dispatch_feed_api(self.service, "POST", "/api/rerank", cand_bytes)
        self.assertEqual(st_rr, 200)
        slate_id = body_rr["slate_id"]

        st_list, body_list = dispatch_feed_api(self.service, "GET", "/api/slates?limit=5")
        self.assertEqual(st_list, 200)
        self.assertEqual(body_list["count"], 1)

        st_det, body_det = dispatch_feed_api(self.service, "GET", f"/api/slates/{slate_id}")
        self.assertEqual(st_det, 200)
        self.assertEqual(body_det["summary"]["slate_id"], slate_id)

    def test_dispatch_feed_api_recycle_lifecycle_and_idempotency(self) -> None:
        """M8 /api/recycle reclaims exposures, replays idempotently, and exposes verifiable ledger."""
        cand_bytes = (_repo_root() / "sample_data" / "short_video_candidates.json").read_bytes()
        st_rr, body_rr = dispatch_feed_api(self.service, "POST", "/api/rerank", cand_bytes)
        self.assertEqual(st_rr, 200)
        slate_id = body_rr["slate_id"]

        recycle_payload = json.dumps({"recycle_id": "rc_e2e_1", "slate_id": slate_id}).encode()
        st_first, first = dispatch_feed_api(self.service, "POST", "/api/recycle", recycle_payload)
        self.assertEqual(st_first, 200)
        self.assertEqual(first["scope_mode"], "full_slate")
        self.assertEqual(first["recycled_exposure_count"], 10)
        self.assertFalse(first["idempotent_replay"])
        self.assertEqual(first["remaining_effective_exposure_count"], 0)
        self.assertEqual(len(first["recycled_exposures"]), 10)

        # Duplicate submission of the same recycle order applies exactly once.
        st_replay, replay = dispatch_feed_api(self.service, "POST", "/api/recycle", recycle_payload)
        self.assertEqual(st_replay, 200)
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(replay["recycled_exposure_count"], 10)

        st_get, got = dispatch_feed_api(self.service, "GET", "/api/recycle/rc_e2e_1")
        self.assertEqual(st_get, 200)
        self.assertEqual(got["recycle_id"], "rc_e2e_1")
        self.assertEqual(len(got["recycled_exposures"]), 10)

        st_miss, miss = dispatch_feed_api(self.service, "GET", "/api/recycle/unknown_order")
        self.assertEqual(st_miss, 404)
        self.assertEqual(miss["error"], "RECYCLE_ORDER_NOT_FOUND")

        # Historical slate record stays intact after recycle.
        st_hist, hist = dispatch_feed_api(self.service, "GET", f"/api/slates/{slate_id}")
        self.assertEqual(st_hist, 200)
        self.assertEqual(len(hist["items"]), 10)

    def test_dispatch_feed_api_recycle_targeted_and_error_codes(self) -> None:
        """M8 targeted recycle and structured 4xx errors for unknown slate / item / bad payload."""
        cand_bytes = (_repo_root() / "sample_data" / "short_video_candidates.json").read_bytes()
        _, body_rr = dispatch_feed_api(self.service, "POST", "/api/rerank", cand_bytes)
        slate_id = body_rr["slate_id"]
        target_item = body_rr["entries"][0]["item_id"]

        targeted = json.dumps(
            {"recycle_id": "rc_e2e_2", "slate_id": slate_id, "item_ids": [target_item]}
        ).encode()
        st_t, body_t = dispatch_feed_api(self.service, "POST", "/api/recycle", targeted)
        self.assertEqual(st_t, 200)
        self.assertEqual(body_t["scope_mode"], "targeted_items")
        self.assertEqual(body_t["recycled_exposure_count"], 1)
        self.assertEqual(body_t["remaining_effective_exposure_count"], 9)

        bad_slate = json.dumps({"recycle_id": "rc_e2e_3", "slate_id": "slate_missing"}).encode()
        st_s, body_s = dispatch_feed_api(self.service, "POST", "/api/recycle", bad_slate)
        self.assertEqual(st_s, 404)
        self.assertEqual(body_s["error"], "SLATE_NOT_FOUND")

        bad_item = json.dumps(
            {"recycle_id": "rc_e2e_4", "slate_id": slate_id, "item_ids": ["vid_missing"]}
        ).encode()
        st_i, body_i = dispatch_feed_api(self.service, "POST", "/api/recycle", bad_item)
        self.assertEqual(st_i, 404)
        self.assertEqual(body_i["error"], "RECYCLE_TARGET_NOT_FOUND")

        bad_req = json.dumps({"slate_id": slate_id}).encode()
        st_b, body_b = dispatch_feed_api(self.service, "POST", "/api/recycle", bad_req)
        self.assertEqual(st_b, 400)
        self.assertEqual(body_b["error"], "FEED_VALIDATION_ERROR")

    def test_dispatch_feed_api_error_handling(self) -> None:
        """Malformed JSON, unknown routes, and missing slates return structured 4xx JSON."""
        st_bad, _ = dispatch_feed_api(self.service, "POST", "/api/rerank", b"{bad-json")
        self.assertEqual(st_bad, 400)

        st_miss, _ = dispatch_feed_api(self.service, "GET", "/api/slates/nonexistent_id")
        self.assertEqual(st_miss, 404)

        st_unk, _ = dispatch_feed_api(self.service, "GET", "/api/unknown")
        self.assertEqual(st_unk, 404)

    def test_live_threading_http_server_serves_healthz_and_rerank(self) -> None:
        """Real stdlib ThreadingHTTPServer answers live HTTP requests over loopback."""
        server = create_http_server("127.0.0.1", 0, self.service)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            payload = (_repo_root() / "sample_data" / "short_video_candidates.json").read_bytes()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/rerank",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                result = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(result["slot_count"], 10)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
