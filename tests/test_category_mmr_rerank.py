"""Unit tests for M5 category_mmr_rerank (TRAP-43 empty & zero-positive safe metrics)."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from feed_diversity_arbiter.author_window_cap import AuthorCapConfig, AuthorWindowCapService
from feed_diversity_arbiter.category_mmr_rerank import (
    CategoryMmrRerankService,
    MmrCandidate,
    MmrConfig,
)
from feed_diversity_arbiter.core import FeedValidationError, SlateDatabase


class TestCategoryMmrRerank(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = SlateDatabase(Path(self._tmp.name) / "mmr.sqlite3")
        self.cap_svc = AuthorWindowCapService(
            self.db,
            AuthorCapConfig(min_author_slot_gap=2, min_topic_slot_gap=1),
        )
        self.config = MmrConfig(
            lambda_relevance=0.70,
            sliding_window_size=4,
            max_same_category_in_window=2,
            max_consecutive_same_category=1,
        )
        self.service = CategoryMmrRerankService(self.config, author_cap_service=self.cap_svc)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_trap43_empty_candidate_pool_returns_zero_metrics_safely(self) -> None:
        """TRAP-43: Empty candidate pool produces zero metrics and empty_pool status without error."""
        result = self.service.rerank([], slate_size=6)
        self.assertEqual(len(result.entries), 0)
        self.assertEqual(result.metrics.metric_status, "empty_pool")
        self.assertEqual(result.metrics.ndcg_at_k, 0.0)
        self.assertEqual(result.metrics.ilad_score, 0.0)
        self.assertEqual(result.metrics.gini_category, 0.0)

    def test_trap43_zero_positive_labels_avoid_division_by_zero(self) -> None:
        """TRAP-43: Candidates with all-zero relevance labels yield ndcg_at_k=0.0 and zero_positive."""
        pool = [
            MmrCandidate("v1", "a1", "food", "none", 0.8, 0.8, 1.0, 1.0, 0.8, ("wok",), relevance_label=0.0),
            MmrCandidate("v2", "a2", "tech", "none", 0.7, 0.7, 1.0, 1.0, 0.7, ("soc",), relevance_label=0.0),
            MmrCandidate("v3", "a3", "music", "none", 0.6, 0.6, 1.0, 1.0, 0.6, ("bass",), relevance_label=0.0),
        ]
        result = self.service.rerank(pool, slate_size=3)
        self.assertEqual(len(result.entries), 3)
        self.assertEqual(result.metrics.metric_status, "zero_positive")
        self.assertEqual(result.metrics.ndcg_at_k, 0.0)
        self.assertTrue(math.isfinite(result.metrics.ilad_score))
        self.assertGreater(result.metrics.ilad_score, 0.5)

    def test_sliding_window_breaks_same_category_runs(self) -> None:
        """Consecutive high-scoring same-category items are dispersed across sliding windows."""
        pool = [
            MmrCandidate("f1", "a1", "food", "none", 0.9, 0.95, 1.0, 1.0, 0.95, ("noodle",), relevance_label=3.0),
            MmrCandidate("f2", "a2", "food", "none", 0.9, 0.94, 1.0, 1.0, 0.94, ("noodle",), relevance_label=3.0),
            MmrCandidate("f3", "a3", "food", "none", 0.9, 0.93, 1.0, 1.0, 0.93, ("rice",), relevance_label=2.0),
            MmrCandidate("t1", "a4", "tech", "none", 0.8, 0.85, 1.0, 1.0, 0.85, ("cpu",), relevance_label=2.0),
            MmrCandidate("m1", "a5", "music", "none", 0.8, 0.84, 1.0, 1.0, 0.84, ("jazz",), relevance_label=2.0),
            MmrCandidate("c1", "a6", "craft", "none", 0.7, 0.80, 1.0, 1.0, 0.80, ("clay",), relevance_label=2.0),
            MmrCandidate("tr1", "a7", "travel", "none", 0.7, 0.78, 1.0, 1.0, 0.78, ("coast",), relevance_label=2.0),
        ]
        result = self.service.rerank(pool, slate_size=6)
        cats = [e.primary_category for e in result.entries]

        self.assertEqual(result.relaxed_slots, 0)
        for idx in range(len(cats) - 1):
            self.assertNotEqual(cats[idx], cats[idx + 1])
        self.assertLessEqual(result.metrics.max_window_category_count, 2)
        self.assertEqual(result.metrics.metric_status, "ok")
        self.assertGreater(result.metrics.ndcg_at_k, 0.7)

    def test_mmr_respects_author_spacing_service_integration(self) -> None:
        """MMR delegates slot spacing checks to M4 AuthorWindowCapService."""
        pool = [
            MmrCandidate("v1", "spammer", "food", "none", 0.9, 0.95, 1.0, 1.0, 0.95, ("a",), relevance_label=2.0),
            MmrCandidate("v2", "spammer", "tech", "none", 0.9, 0.92, 1.0, 1.0, 0.92, ("b",), relevance_label=2.0),
            MmrCandidate("v3", "clean_1", "music", "none", 0.8, 0.78, 1.0, 1.0, 0.78, ("c",), relevance_label=2.0),
            MmrCandidate("v4", "clean_2", "travel", "none", 0.8, 0.76, 1.0, 1.0, 0.76, ("d",), relevance_label=2.0),
        ]
        result = self.service.rerank(pool, slate_size=4)
        authors = [e.author_id for e in result.entries]
        self.assertEqual(authors[0], "spammer")
        self.assertNotEqual(authors[1], "spammer")
        self.assertNotEqual(authors[2], "spammer")

    def test_graceful_relaxation_under_monoculture_pool(self) -> None:
        """When all candidates share one category, MMR relaxes constraints rather than failing."""
        pool = [
            MmrCandidate(f"m_{i}", f"a_{i}", "food", "none", 0.7, 0.8 - i * 0.05, 1.0, 1.0, 0.8 - i * 0.05, ("t",), relevance_label=1.0)
            for i in range(4)
        ]
        result = self.service.rerank(pool, slate_size=4)
        self.assertEqual(len(result.entries), 4)
        self.assertGreater(result.relaxed_slots, 0)

    def test_invalid_mmr_lambda_raises_validation_error(self) -> None:
        """Out-of-range lambda_relevance raises FeedValidationError."""
        with self.assertRaises(FeedValidationError):
            CategoryMmrRerankService(MmrConfig(lambda_relevance=1.5))


if __name__ == "__main__":
    unittest.main()
