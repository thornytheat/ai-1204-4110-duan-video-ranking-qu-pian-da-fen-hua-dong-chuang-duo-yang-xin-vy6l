"""Unit tests for M8 exposure_recycle invalid-impression reclaim semantics."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from feed_diversity_arbiter.author_window_cap.contracts import ExposureRecord
from feed_diversity_arbiter.core import (
    FeedValidationError,
    RecycleOrderNotFoundError,
    RecycleTargetNotFoundError,
    SlateDatabase,
    SlateNotFoundError,
    load_rerank_config,
)
from feed_diversity_arbiter.exposure_recycle import (
    SCOPE_FULL_SLATE,
    SCOPE_TARGETED_ITEMS,
    STATUS_APPLIED,
    STATUS_NO_EFFECTIVE,
    ExposureRecycleRequest,
    ExposureRecycleService,
)
from feed_diversity_arbiter.feed_slate_recorder import (
    FeedSlateRecorderService,
    SlateRerankRequest,
)


def _sample_fixture() -> dict:
    path = Path(__file__).resolve().parents[1] / "sample_data" / "short_video_candidates.json"
    return json.loads(path.read_text(encoding="utf-8"))


class TestExposureRecycle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "recycle.sqlite3"
        self.db = SlateDatabase(self.db_path)
        self.config = load_rerank_config()
        self.service = FeedSlateRecorderService(self.db, self.config)
        self.recycle_service = ExposureRecycleService(self.db)
        self.fixture = _sample_fixture()
        self.req_ts = float(self.fixture["request_ts"])
        self.service.update_viral_topics(self.fixture["initial_trends"], updated_ts=self.req_ts)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _emit_slate(self, user_id: str = "u_recycle", offset: float = 0.0) -> str:
        report = self.service.rerank_and_record(
            SlateRerankRequest(
                user_id=user_id,
                user_segment="evening_commute",
                request_ts=self.req_ts + offset,
                candidates=tuple(self.fixture["candidates"]),
                slate_size=10,
                persist_state=True,
            )
        )
        return report.slate_id

    def test_full_slate_recycle_releases_all_effective_exposures_and_recalculates_caps(self) -> None:
        """Slate-only order: system adjudicates full scope; M4 caps recompute on remaining exposures."""
        user_id = "u_full"
        slate_id = self._emit_slate(user_id)

        before = self.service.author_cap_service.load_window_snapshot(
            user_id, request_ts=self.req_ts + 600.0
        )
        self.assertEqual(before.total_impressions, 10)

        result = self.recycle_service.recycle(
            ExposureRecycleRequest(recycle_id="rc_001", slate_id=slate_id)
        )

        self.assertEqual(result.scope_mode, SCOPE_FULL_SLATE)
        self.assertEqual(result.status, STATUS_APPLIED)
        self.assertFalse(result.idempotent_replay)
        self.assertEqual(result.recycled_exposure_count, 10)
        self.assertEqual(len(result.recycled_exposures), 10)
        self.assertEqual(result.remaining_effective_exposure_count, 0)
        self.assertIn("系统裁定", result.scope_note)

        # M4 frequency caps now see zero effective exposures from the recycled slate.
        after = self.service.author_cap_service.load_window_snapshot(
            user_id, request_ts=self.req_ts + 600.0
        )
        self.assertEqual(after.total_impressions, 0)
        self.assertEqual(after.author_counts, {})
        self.assertEqual(after.topic_counts, {})

        # Soft-marked rows remain in place; history tables are untouched.
        with self.db.connect() as conn:
            marked = conn.execute(
                "SELECT COUNT(*) AS c FROM author_impressions WHERE recycle_id = ?",
                ("rc_001",),
            ).fetchone()["c"]
            self.assertEqual(marked, 10)
            ledger_rows = conn.execute(
                "SELECT COUNT(*) AS c FROM exposure_recycle_ledger WHERE recycle_id = ?",
                ("rc_001",),
            ).fetchone()["c"]
            self.assertEqual(ledger_rows, 10)
        detail = self.service.get_slate(slate_id)
        self.assertIsNotNone(detail)
        self.assertEqual(len(detail.items), 10)

    def test_recycled_cold_creator_slots_release_cold_start_quota(self) -> None:
        """Cold-start quota consumed by recycled cold slots is reversed per creator/segment."""
        slate_id = self._emit_slate("u_cold")
        ledger_before = {
            row.creator_id: row.consumed_slots
            for row in self.service.cold_boost_service.list_ledger("evening_commute")
        }
        self.assertTrue(ledger_before)

        result = self.recycle_service.recycle(
            ExposureRecycleRequest(recycle_id="rc_cold", slate_id=slate_id)
        )
        cold_released = result.cold_quota_released_count
        self.assertGreater(cold_released, 0)

        ledger_after = {
            row.creator_id: row.consumed_slots
            for row in self.service.cold_boost_service.list_ledger("evening_commute")
        }
        delta_total = sum(ledger_before.values()) - sum(ledger_after.values())
        self.assertEqual(delta_total, cold_released)
        for creator_id, before_val in ledger_before.items():
            self.assertLessEqual(ledger_after.get(creator_id, 0), before_val)

        # Next slate's M6 planning still works and rotates against the released quota.
        next_id = self._emit_slate("u_cold", offset=30.0)
        self.assertTrue(next_id)

    def test_targeted_items_recycle_only_releases_named_exposures(self) -> None:
        """Item-level order recycles named item exposures; unconfirmed/other exposures still occupy caps."""
        user_id = "u_target"
        slate_id = self._emit_slate(user_id)
        detail = self.service.get_slate(slate_id)
        assert detail is not None
        target_item = detail.items[0]["item_id"]
        target_author = detail.items[0]["author_id"]

        # An unconfirmed exposure (no slate provenance) must keep occupying frequency caps.
        self.service.author_cap_service.record_impressions(
            [
                ExposureRecord(
                    user_id=user_id,
                    author_id="auth_unconfirmed",
                    topic_id="topic_unconfirmed",
                    item_id="vid_orphan",
                    slot_index=0,
                    served_ts=self.req_ts,
                    slate_id=None,
                )
            ]
        )

        result = self.recycle_service.recycle(
            ExposureRecycleRequest(
                recycle_id="rc_target",
                slate_id=slate_id,
                item_ids=(target_item,),
            )
        )
        self.assertEqual(result.scope_mode, SCOPE_TARGETED_ITEMS)
        self.assertEqual(result.status, STATUS_APPLIED)
        self.assertEqual(result.recycled_exposure_count, 1)
        self.assertEqual(result.recycled_exposures[0].item_id, target_item)
        self.assertEqual(result.remaining_effective_exposure_count, 9)

        snap = self.service.author_cap_service.load_window_snapshot(
            user_id, request_ts=self.req_ts + 600.0
        )
        # 9 remaining slate exposures + 1 unconfirmed orphan exposure.
        self.assertEqual(snap.total_impressions, 10)
        self.assertEqual(snap.author_counts.get("auth_unconfirmed"), 1)
        self.assertNotIn(target_author, snap.author_counts)

    def test_unknown_target_item_raises_not_found_and_changes_nothing(self) -> None:
        slate_id = self._emit_slate("u_bad_target")
        with self.assertRaises(RecycleTargetNotFoundError) as ctx:
            self.recycle_service.recycle(
                ExposureRecycleRequest(
                    recycle_id="rc_bad",
                    slate_id=slate_id,
                    item_ids=("vid_does_not_exist",),
                )
            )
        self.assertEqual(ctx.exception.details["unresolved_item_ids"], ["vid_does_not_exist"])

        with self.db.connect() as conn:
            orders = conn.execute("SELECT COUNT(*) AS c FROM exposure_recycle_orders").fetchone()["c"]
            marked = conn.execute(
                "SELECT COUNT(*) AS c FROM author_impressions WHERE recycle_id IS NOT NULL"
            ).fetchone()["c"]
        self.assertEqual(orders, 0)
        self.assertEqual(marked, 0)

    def test_duplicate_order_submission_is_idempotent_and_applies_once(self) -> None:
        user_id = "u_idem"
        slate_id = self._emit_slate(user_id)
        first = self.recycle_service.recycle(
            ExposureRecycleRequest(recycle_id="rc_dup", slate_id=slate_id, item_ids=())
        )
        second = self.recycle_service.recycle(
            ExposureRecycleRequest(recycle_id="rc_dup", slate_id=slate_id, item_ids=())
        )
        third = self.recycle_service.recycle(
            ExposureRecycleRequest(recycle_id="rc_dup", slate_id=slate_id, item_ids=())
        )

        self.assertFalse(first.idempotent_replay)
        self.assertTrue(second.idempotent_replay)
        self.assertTrue(third.idempotent_replay)
        self.assertEqual(second.recycled_exposure_count, 10)
        self.assertEqual(third.recycled_exposure_count, 10)
        self.assertEqual(len(second.recycled_exposures), 10)

        with self.db.connect() as conn:
            order_rows = conn.execute(
                "SELECT COUNT(*) AS c FROM exposure_recycle_orders WHERE recycle_id = 'rc_dup'"
            ).fetchone()["c"]
            ledger_rows = conn.execute(
                "SELECT COUNT(*) AS c FROM exposure_recycle_ledger WHERE recycle_id = 'rc_dup'"
            ).fetchone()["c"]
            marked = conn.execute(
                "SELECT COUNT(*) AS c FROM author_impressions WHERE recycle_id = 'rc_dup'"
            ).fetchone()["c"]
        self.assertEqual(order_rows, 1)
        self.assertEqual(ledger_rows, 10)
        self.assertEqual(marked, 10)

        fetched = self.recycle_service.get_recycle_order("rc_dup")
        self.assertEqual(fetched.recycle_id, "rc_dup")
        self.assertEqual(fetched.recycled_exposure_count, 10)

    def test_second_order_on_fully_recycled_slate_is_no_effective_and_releases_nothing(self) -> None:
        slate_id = self._emit_slate("u_twice")
        first = self.recycle_service.recycle(
            ExposureRecycleRequest(recycle_id="rc_a", slate_id=slate_id)
        )
        second = self.recycle_service.recycle(
            ExposureRecycleRequest(recycle_id="rc_b", slate_id=slate_id)
        )
        self.assertEqual(first.status, STATUS_APPLIED)
        self.assertEqual(second.status, STATUS_NO_EFFECTIVE)
        self.assertEqual(second.recycled_exposure_count, 0)
        self.assertEqual(second.cold_quota_released_count, 0)
        self.assertEqual(second.remaining_effective_exposure_count, 0)

        orders = self.recycle_service.list_recycle_orders(slate_id=slate_id)
        self.assertEqual([o.recycle_id for o in orders], ["rc_a", "rc_b"])

    def test_recycle_unknown_slate_and_unknown_order_raise_domain_errors(self) -> None:
        with self.assertRaises(SlateNotFoundError):
            self.recycle_service.recycle(
                ExposureRecycleRequest(recycle_id="rc_x", slate_id="slate_missing")
            )
        with self.assertRaises(RecycleOrderNotFoundError):
            self.recycle_service.get_recycle_order("never_submitted")

    def test_invalid_request_payload_rejected(self) -> None:
        with self.assertRaises(FeedValidationError):
            ExposureRecycleRequest.from_payload({"slate_id": "s1"})
        with self.assertRaises(FeedValidationError):
            ExposureRecycleRequest.from_payload({"recycle_id": "r1"})
        with self.assertRaises(FeedValidationError):
            ExposureRecycleRequest.from_payload(
                {"recycle_id": "r1", "slate_id": "s1", "item_ids": "vid_1"}
            )

    def test_historical_slate_payload_remains_unchanged_after_recycle(self) -> None:
        slate_id = self._emit_slate("u_hist")
        before = self.service.get_slate(slate_id)
        assert before is not None
        payload_before = json.dumps(before.to_dict(), sort_keys=True)

        self.recycle_service.recycle(
            ExposureRecycleRequest(recycle_id="rc_hist", slate_id=slate_id)
        )

        after = self.service.get_slate(slate_id)
        assert after is not None
        payload_after = json.dumps(after.to_dict(), sort_keys=True)
        self.assertEqual(payload_before, payload_after)

    def test_next_recommendation_runs_on_remaining_valid_exposures(self) -> None:
        """After recycling half a slate, the following request counts only remaining exposures."""
        user_id = "u_next"
        slate_id = self._emit_slate(user_id)
        detail = self.service.get_slate(slate_id)
        assert detail is not None
        first_five = [row["item_id"] for row in detail.items[:5]]

        self.recycle_service.recycle(
            ExposureRecycleRequest(
                recycle_id="rc_half",
                slate_id=slate_id,
                item_ids=tuple(first_five),
            )
        )
        snap = self.service.author_cap_service.load_window_snapshot(
            user_id, request_ts=self.req_ts + 600.0
        )
        self.assertEqual(snap.total_impressions, 5)

        next_report = self.service.rerank_and_record(
            SlateRerankRequest(
                user_id=user_id,
                user_segment="evening_commute",
                request_ts=self.req_ts + 600.0,
                candidates=tuple(self.fixture["candidates"]),
                slate_size=10,
                persist_state=True,
            )
        )
        self.assertEqual(len(next_report.entries), 10)
        later_snap = self.service.author_cap_service.load_window_snapshot(
            user_id, request_ts=self.req_ts + 601.0
        )
        self.assertEqual(later_snap.total_impressions, 15)


class TestRecycleSchemaMigration(unittest.TestCase):
    def test_legacy_author_impressions_table_gains_recycle_columns(self) -> None:
        """Pre-M8 databases keep their rows while acquiring recycle marker columns."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_file = Path(tmp.name) / "legacy.sqlite3"

        import sqlite3

        conn = sqlite3.connect(db_file)
        conn.execute(
            "CREATE TABLE author_impressions ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, author_id TEXT, topic_id TEXT,"
            " item_id TEXT, slot_index INTEGER, served_ts REAL)"
        )
        conn.execute(
            "INSERT INTO author_impressions (user_id, author_id, topic_id, item_id, slot_index, served_ts)"
            " VALUES ('u1', 'a1', 't1', 'v1', 0, 100.0)"
        )
        conn.commit()
        conn.close()

        db = SlateDatabase(db_file)
        svc = FeedSlateRecorderService(db, load_rerank_config())
        snap = svc.author_cap_service.load_window_snapshot("u1", request_ts=200.0)
        self.assertEqual(snap.total_impressions, 1)
        with db.connect() as check:
            cols = {row["name"] for row in check.execute("PRAGMA table_info(author_impressions);")}
        self.assertTrue({"slate_id", "recycle_id", "recycled_ts"}.issubset(cols))


if __name__ == "__main__":
    unittest.main()
