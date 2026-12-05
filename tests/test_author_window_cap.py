"""Unit tests for M4 author_window_cap SQLite WAL rolling frequency capper."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from feed_diversity_arbiter.author_window_cap import (
    AuthorCapConfig,
    AuthorWindowCapService,
    ExposureRecord,
)
from feed_diversity_arbiter.core import FeedValidationError, SlateDatabase


class TestAuthorWindowCap(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = SlateDatabase(Path(self._tmp.name) / "author_cap.sqlite3")
        self.config = AuthorCapConfig(
            lookback_sec=3600.0,
            max_author_impressions_in_window=2,
            max_topic_impressions_in_window=3,
            min_author_slot_gap=3,
            min_topic_slot_gap=2,
            soft_fatigue_penalty=0.20,
        )
        self.service = AuthorWindowCapService(self.db, self.config)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_rolling_window_suppresses_author_at_cap_and_expires_old_hits(self) -> None:
        """Exposures inside [req-3600, req) count toward cap; older ones expire automatically."""
        req_ts = 10000.0
        self.service.record_impressions(
            [
                ExposureRecord("u1", "auth_a", "none", "v1", 0, req_ts - 4000.0),
                ExposureRecord("u1", "auth_a", "none", "v2", 1, req_ts - 1800.0),
                ExposureRecord("u1", "auth_a", "none", "v3", 2, req_ts - 300.0),
            ]
        )
        snap = self.service.load_window_snapshot("u1", request_ts=req_ts)
        self.assertEqual(snap.author_counts["auth_a"], 2)

        decision = self.service.evaluate_candidate(
            item_id="v4", author_id="auth_a", topic_id="none", snapshot=snap
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "author_window_cap_reached")

        # Advance time so one of the two exposures falls outside the 3600s lookback
        later_snap = self.service.load_window_snapshot("u1", request_ts=req_ts + 2000.0)
        later_dec = self.service.evaluate_candidate(
            item_id="v4", author_id="auth_a", topic_id="none", snapshot=later_snap
        )
        self.assertTrue(later_dec.allowed)
        self.assertEqual(later_dec.prior_author_hits, 1)
        self.assertAlmostEqual(later_dec.fatigue_multiplier, 0.80, places=6)

    def test_topic_window_cap_blocks_saturated_topic(self) -> None:
        """Reaching max_topic_impressions_in_window blocks additional items on the same hot topic."""
        req_ts = 10000.0
        self.service.record_impressions(
            [
                ExposureRecord("u2", "a1", "topic_hot", "v1", 0, req_ts - 500.0),
                ExposureRecord("u2", "a2", "topic_hot", "v2", 1, req_ts - 400.0),
                ExposureRecord("u2", "a3", "topic_hot", "v3", 2, req_ts - 300.0),
            ]
        )
        snap = self.service.load_window_snapshot("u2", request_ts=req_ts)
        dec = self.service.evaluate_candidate(
            item_id="v4", author_id="a4", topic_id="topic_hot", snapshot=snap
        )
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.reason, "topic_window_cap_reached")

    def test_in_slate_author_and_topic_slot_gap_enforcement(self) -> None:
        """Same author within min_author_slot_gap or same topic within min_topic_slot_gap is rejected."""
        selected_authors = ["a1", "a2", "a3"]
        selected_topics = ["t1", "none", "t2"]

        # Slot index would be 3; a1 was at 0 -> gap = 3 <= min_author_slot_gap (3) -> blocked
        v_author = self.service.check_slot_spacing(
            selected_authors=selected_authors,
            selected_topics=selected_topics,
            candidate_author="a1",
            candidate_topic="none",
        )
        self.assertFalse(v_author.allowed)
        self.assertEqual(v_author.violated_rule, "author_slot_gap")

        # t2 was at slot 2 -> gap = 1 <= min_topic_slot_gap (2) -> blocked
        v_topic = self.service.check_slot_spacing(
            selected_authors=selected_authors,
            selected_topics=selected_topics,
            candidate_author="a4",
            candidate_topic="t2",
        )
        self.assertFalse(v_topic.allowed)
        self.assertEqual(v_topic.violated_rule, "topic_slot_gap")

        # After 4 items, a1 at 0 has distance 4 > 3 -> allowed
        v_ok = self.service.check_slot_spacing(
            selected_authors=["a1", "a2", "a3", "a4"],
            selected_topics=["t1", "none", "t2", "none"],
            candidate_author="a1",
            candidate_topic="t1",
        )
        self.assertTrue(v_ok.allowed)

    def test_combined_prior_plus_in_slate_author_quota(self) -> None:
        """Prior SQLite hits plus in-slate count cannot exceed max_author_impressions_in_window."""
        verdict = self.service.check_slot_spacing(
            selected_authors=["a1", "a2", "a3", "a4"],
            selected_topics=["none", "none", "none", "none"],
            candidate_author="a1",
            candidate_topic="none",
            in_slate_author_counts={"a1": 1},
            prior_author_hits=1,
        )
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.violated_rule, "author_combined_quota")

    def test_audit_slate_spacing_reports_exact_violation_counts(self) -> None:
        """Audit counts both author and topic spacing violations on a sequence."""
        clean = self.service.audit_slate_spacing(
            ["a1", "a2", "a3", "a4", "a1"],
            ["t1", "none", "none", "t1", "none"],
        )
        self.assertEqual(clean["author_spacing_violations"], 0)
        self.assertEqual(clean["topic_spacing_violations"], 0)

        dirty = self.service.audit_slate_spacing(
            ["a1", "a1", "a2", "a3"],
            ["t1", "t1", "none", "none"],
        )
        self.assertEqual(dirty["author_spacing_violations"], 1)
        self.assertEqual(dirty["topic_spacing_violations"], 1)

    def test_invalid_config_or_blank_user_raises_validation_error(self) -> None:
        """Invalid lookback or empty user_id raises FeedValidationError."""
        with self.assertRaises(FeedValidationError):
            AuthorWindowCapService(self.db, AuthorCapConfig(lookback_sec=0.0))
        with self.assertRaises(FeedValidationError):
            self.service.load_window_snapshot("   ", request_ts=1000.0)


if __name__ == "__main__":
    unittest.main()
