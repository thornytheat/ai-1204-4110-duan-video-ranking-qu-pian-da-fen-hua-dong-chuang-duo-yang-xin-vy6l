"""Unit tests for M3 viral_decay_clock (TRAP-23 half-open freshness windows)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from feed_diversity_arbiter.core import ClockWindowError, SlateDatabase
from feed_diversity_arbiter.viral_decay_clock import (
    DecayConfig,
    TopicLifecycleSpec,
    ViralDecayClockService,
)


class TestViralDecayClock(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = SlateDatabase(Path(self._tmp.name) / "viral.sqlite3")
        self.service = ViralDecayClockService(self.db, DecayConfig())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_trap23_half_open_window_includes_publish_excludes_expire(self) -> None:
        """TRAP-23: [publish_ts, expire_ts) is active at publish_ts and expired at exact expire_ts."""
        spec = TopicLifecycleSpec(
            topic_id="topic_flash",
            label="Flash Trend",
            publish_ts=1000.0,
            expire_ts=5000.0,
            half_life_sec=2000.0,
            peak_boost=1.50,
            heat_velocity=0.0,
        )
        self.service.upsert_topics([spec], updated_ts=1000.0)

        before = self.service.evaluate_topic("topic_flash", query_ts=999.999)
        at_start = self.service.evaluate_topic("topic_flash", query_ts=1000.0)
        before_end = self.service.evaluate_topic("topic_flash", query_ts=4999.999)
        at_end = self.service.evaluate_topic("topic_flash", query_ts=5000.0)

        self.assertEqual(before.lifecycle_state, "scheduled")
        self.assertEqual(before.decay_multiplier, 1.0)
        self.assertEqual(at_start.lifecycle_state, "peak")
        self.assertAlmostEqual(at_start.decay_multiplier, 1.50, places=6)
        self.assertIn(before_end.lifecycle_state, {"decaying", "tail"})
        self.assertGreater(before_end.decay_multiplier, 1.0)
        self.assertEqual(at_end.lifecycle_state, "expired")
        self.assertEqual(at_end.decay_multiplier, 1.0)

    def test_trap23_adjacent_windows_never_double_count_boundary(self) -> None:
        """TRAP-23: Consecutive windows [1000, 2000) and [2000, 3000) have exactly one active at 2000."""
        w1 = TopicLifecycleSpec("wave_1", "Wave 1", 1000.0, 2000.0, 500.0, 1.40, 0.0)
        w2 = TopicLifecycleSpec("wave_2", "Wave 2", 2000.0, 3000.0, 500.0, 1.40, 0.0)
        self.service.upsert_topics([w1, w2], updated_ts=1000.0)

        evals = self.service.evaluate_many(["wave_1", "wave_2"], query_ts=2000.0)
        self.assertEqual(evals["wave_1"].lifecycle_state, "expired")
        self.assertEqual(evals["wave_1"].decay_multiplier, 1.0)
        self.assertEqual(evals["wave_2"].lifecycle_state, "peak")
        self.assertAlmostEqual(evals["wave_2"].decay_multiplier, 1.40, places=6)

    def test_half_life_exponential_decay_accuracy(self) -> None:
        """After exactly one half-life (zero velocity), boost delta halves precisely."""
        spec = TopicLifecycleSpec("topic_hl", "Half Life", 1000.0, 9000.0, 1800.0, 1.40, 0.0)
        self.service.upsert_topics([spec], updated_ts=1000.0)

        at_1hl = self.service.evaluate_topic("topic_hl", query_ts=2800.0)
        at_2hl = self.service.evaluate_topic("topic_hl", query_ts=4600.0)

        self.assertAlmostEqual(at_1hl.decay_multiplier, 1.20, places=6)
        self.assertAlmostEqual(at_2hl.decay_multiplier, 1.10, places=6)

    def test_positive_velocity_slows_decay_and_clamps_to_max_boost(self) -> None:
        """Positive heat_velocity boosts retention while respecting max_boost_multiplier ceiling."""
        calm = TopicLifecycleSpec("t_calm", "Calm", 1000.0, 9000.0, 1800.0, 1.50, 0.0)
        surging = TopicLifecycleSpec("t_surge", "Surging", 1000.0, 9000.0, 1800.0, 2.50, 4.0)
        self.service.upsert_topics([calm, surging], updated_ts=1000.0)

        ev_calm = self.service.evaluate_topic("t_calm", query_ts=2800.0)
        ev_surge = self.service.evaluate_topic("t_surge", query_ts=2800.0)
        ev_peak = self.service.evaluate_topic("t_surge", query_ts=1000.0)

        self.assertGreater(ev_surge.decay_multiplier, ev_calm.decay_multiplier)
        self.assertLessEqual(ev_peak.decay_multiplier, self.service.config.max_boost_multiplier)

    def test_sqlite_wal_upsert_overwrites_existing_topic_state(self) -> None:
        """Upserting an existing topic_id persists updated lifecycle parameters in SQLite WAL."""
        self.assertEqual(self.db.journal_mode(), "wal")
        self.service.upsert_topics(
            [TopicLifecycleSpec("t_upd", "V1", 1000.0, 4000.0, 1000.0, 1.30, 0.0)],
            updated_ts=1000.0,
        )
        self.service.upsert_topics(
            [TopicLifecycleSpec("t_upd", "V2", 1000.0, 8000.0, 2000.0, 1.55, 1.0)],
            updated_ts=1500.0,
        )
        loaded = self.service.get_topic("t_upd")
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.label, "V2")
        self.assertEqual(loaded.expire_ts, 8000.0)
        self.assertEqual(len(self.service.list_topics()), 1)

    def test_invalid_window_bounds_raise_clock_window_error(self) -> None:
        """expire_ts <= publish_ts or non-positive half-life raises ClockWindowError."""
        bad_window = TopicLifecycleSpec("t_bad", "Bad", 5000.0, 5000.0, 600.0, 1.30)
        with self.assertRaises(ClockWindowError):
            self.service.upsert_topics([bad_window])

        bad_hl = TopicLifecycleSpec("t_bad_hl", "Bad HL", 1000.0, 5000.0, 0.0, 1.30)
        with self.assertRaises(ClockWindowError):
            self.service.upsert_topics([bad_hl])


if __name__ == "__main__":
    unittest.main()
