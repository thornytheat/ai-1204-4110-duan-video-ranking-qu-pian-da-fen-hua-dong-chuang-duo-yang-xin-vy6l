"""Unit tests for M7 feed_slate_recorder cross-module WAL state propagation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from feed_diversity_arbiter.core import FeedValidationError, SlateDatabase, load_rerank_config
from feed_diversity_arbiter.feed_slate_recorder import (
    FeedSlateRecorderService,
    SlateRerankRequest,
)


def _sample_fixture() -> dict:
    path = Path(__file__).resolve().parents[1] / "sample_data" / "short_video_candidates.json"
    return json.loads(path.read_text(encoding="utf-8"))


class TestFeedSlateRecorder(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "recorder.sqlite3"
        self.db = SlateDatabase(self.db_path)
        self.config = load_rerank_config()
        self.service = FeedSlateRecorderService(self.db, self.config)
        self.fixture = _sample_fixture()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_rerank_propagates_state_across_m3_m4_m6_and_m7(self) -> None:
        """Emitting a slate evaluates M3 decay and writes M4 impressions, M6 ledger, and M7 slates."""
        req_ts = float(self.fixture["request_ts"])
        self.service.update_viral_topics(self.fixture["initial_trends"], updated_ts=req_ts)

        req = SlateRerankRequest(
            user_id=str(self.fixture["user_id"]),
            user_segment="evening_commute",
            request_ts=req_ts,
            candidates=tuple(self.fixture["candidates"]),
            slate_size=10,
            persist_state=True,
        )
        report = self.service.rerank_and_record(req)

        self.assertEqual(len(report.entries), 10)
        self.assertEqual(report.state_propagated["author_impressions_recorded"], 10)
        self.assertGreaterEqual(report.state_propagated["cold_creator_grants_recorded"], 1)
        self.assertGreaterEqual(report.state_propagated["viral_topics_evaluated"], 3)

        # Verify M4 snapshot now reflects recorded impressions
        snap = self.service.author_cap_service.load_window_snapshot(
            str(self.fixture["user_id"]),
            request_ts=req_ts + 60.0,
        )
        self.assertEqual(snap.total_impressions, 10)

        # Verify M6 ledger recorded cold creator grants
        ledger = self.service.cold_boost_service.list_ledger("evening_commute")
        self.assertGreaterEqual(len(ledger), 1)

        # Verify M7 persisted slate detail matches emitted items
        detail = self.service.get_slate(report.slate_id)
        self.assertIsNotNone(detail)
        assert detail is not None
        self.assertEqual(len(detail.items), 10)
        self.assertEqual(detail.summary.slot_count, 10)

    def test_second_request_enforces_author_cap_from_first_slate(self) -> None:
        """Consecutive requests for the same user suppress authors who hit rolling window cap."""
        req_ts = float(self.fixture["request_ts"])
        self.service.update_viral_topics(self.fixture["initial_trends"], updated_ts=req_ts)

        # Run two consecutive slates so top repeated authors hit max_author_impressions_in_window=2
        for step in range(2):
            self.service.rerank_and_record(
                SlateRerankRequest(
                    user_id="u_repeat",
                    user_segment="seg_rep",
                    request_ts=req_ts + step * 300.0,
                    candidates=tuple(self.fixture["candidates"]),
                    slate_size=10,
                    persist_state=True,
                )
            )

        third_report = self.service.rerank_and_record(
            SlateRerankRequest(
                user_id="u_repeat",
                user_segment="seg_rep",
                request_ts=req_ts + 600.0,
                candidates=tuple(self.fixture["candidates"]),
                slate_size=10,
                persist_state=True,
            )
        )
        self.assertGreater(len(third_report.cap_suppressed_items), 0)
        self.assertEqual(len(self.service.list_slates(user_id="u_repeat")), 3)

    def test_expired_viral_topic_at_boundary_gets_neutral_decay(self) -> None:
        """topic_marathon_core expires exactly at request_ts and receives multiplier 1.0."""
        req_ts = float(self.fixture["request_ts"])
        self.service.update_viral_topics(self.fixture["initial_trends"], updated_ts=req_ts)
        report = self.service.rerank_and_record(
            SlateRerankRequest(
                user_id="u_decay_check",
                request_ts=req_ts,
                candidates=tuple(self.fixture["candidates"]),
                slate_size=8,
                persist_state=False,
            )
        )
        marathon_eval = report.viral_decay_evaluations["topic_marathon_core"]
        night_eval = report.viral_decay_evaluations["topic_night_market_2026"]
        self.assertEqual(marathon_eval["lifecycle_state"], "expired")
        self.assertEqual(marathon_eval["decay_multiplier"], 1.0)
        self.assertGreater(night_eval["decay_multiplier"], 1.0)

    def test_atomic_snapshot_written_and_readable(self) -> None:
        """Providing snapshot_path writes an atomic JSON audit report to disk."""
        snap_path = Path(self._tmp.name) / "snaps" / "audit.json"
        req = SlateRerankRequest(
            user_id="u_snap",
            request_ts=float(self.fixture["request_ts"]),
            candidates=tuple(self.fixture["candidates"][:6]),
            slate_size=5,
            persist_state=True,
            snapshot_path=str(snap_path),
        )
        report = self.service.rerank_and_record(req)
        self.assertEqual(report.snapshot_written, str(snap_path))
        self.assertTrue(snap_path.is_file())
        parsed = json.loads(snap_path.read_text(encoding="utf-8"))
        self.assertEqual(parsed["slate_id"], report.slate_id)
        self.assertEqual(parsed["slot_count"], 5)

    def test_persist_state_false_does_not_mutate_sqlite_tables(self) -> None:
        """Dry-run mode (persist_state=False) leaves feed_slates and author_impressions untouched."""
        req = SlateRerankRequest(
            user_id="u_dryrun",
            request_ts=float(self.fixture["request_ts"]),
            candidates=tuple(self.fixture["candidates"][:6]),
            slate_size=5,
            persist_state=False,
        )
        report = self.service.rerank_and_record(req)
        self.assertEqual(report.state_propagated["author_impressions_recorded"], 0)
        self.assertEqual(len(self.service.list_slates(user_id="u_dryrun")), 0)

    def test_empty_user_id_or_negative_slate_size_raises_validation_error(self) -> None:
        """Malformed request inputs fail fast with FeedValidationError."""
        with self.assertRaises(FeedValidationError):
            self.service.rerank_and_record(
                SlateRerankRequest(user_id="", request_ts=1000.0, candidates=(), slate_size=5)
            )
        with self.assertRaises(FeedValidationError):
            self.service.rerank_and_record(
                SlateRerankRequest(user_id="u1", request_ts=1000.0, candidates=(), slate_size=-1)
            )


if __name__ == "__main__":
    unittest.main()
