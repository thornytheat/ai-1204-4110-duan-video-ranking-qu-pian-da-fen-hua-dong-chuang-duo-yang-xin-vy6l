"""Unit tests for M1 ips_bias_corrector (TRAP-42 & TRAP-50)."""

from __future__ import annotations

import math
import unittest

from feed_diversity_arbiter.core import FeedValidationError
from feed_diversity_arbiter.ips_bias_corrector import (
    EngagementEvent,
    IpsBiasCorrectorService,
    IpsDebiasConfig,
    RawCandidateSignal,
)


class TestIpsBiasCorrector(unittest.TestCase):
    def setUp(self) -> None:
        self.service = IpsBiasCorrectorService(IpsDebiasConfig())

    def test_trap42_drops_future_and_post_impression_events(self) -> None:
        """TRAP-42: Engagement events at or after request_ts or flagged post-impression are dropped."""
        req_ts = 1764828000.0
        causal_cand = RawCandidateSignal(
            item_id="v_causal",
            author_id="a1",
            primary_category="food",
            topic_id="none",
            logged_position=3,
            finish_rate=0.60,
            like_rate=0.05,
            share_rate=0.01,
            comment_rate=0.005,
            history_events=(
                EngagementEvent("v_causal", req_ts - 600.0, 2, 0.70, 0.08, 0.02, 0.01, False),
                EngagementEvent("v_causal", req_ts, 1, 0.99, 0.50, 0.40, 0.30, False),
                EngagementEvent("v_causal", req_ts + 30.0, 1, 0.99, 0.50, 0.40, 0.30, False),
                EngagementEvent("v_causal", req_ts - 120.0, 1, 0.99, 0.50, 0.40, 0.30, True),
            ),
        )
        clean_cand = RawCandidateSignal(
            item_id="v_causal",
            author_id="a1",
            primary_category="food",
            topic_id="none",
            logged_position=3,
            finish_rate=0.60,
            like_rate=0.05,
            share_rate=0.01,
            comment_rate=0.005,
            history_events=(
                EngagementEvent("v_causal", req_ts - 600.0, 2, 0.70, 0.08, 0.02, 0.01, False),
            ),
        )
        peer = RawCandidateSignal(
            item_id="v_peer",
            author_id="a2",
            primary_category="tech",
            topic_id="none",
            logged_position=1,
            finish_rate=0.80,
            like_rate=0.09,
            share_rate=0.03,
            comment_rate=0.015,
        )

        res_leaked = self.service.debias_and_fuse([causal_cand, peer], request_ts=req_ts)
        res_clean = self.service.debias_and_fuse([clean_cand, peer], request_ts=req_ts)

        self.assertEqual(res_leaked.total_leaked_events_dropped, 3)
        self.assertEqual(res_leaked.total_causal_events, 1)
        self.assertAlmostEqual(
            res_leaked.candidates[0].debiased_score,
            res_clean.candidates[0].debiased_score,
            places=12,
        )

    def test_trap50_heterogeneous_rank_fusion_is_scale_invariant(self) -> None:
        """TRAP-50: Rescaling finish_rate by 100x or share_rate by 0.01x does not alter fused ranks."""
        base_pool = [
            RawCandidateSignal("v1", "a1", "food", "none", 1, 0.85, 0.04, 0.008, 0.004),
            RawCandidateSignal("v2", "a2", "tech", "none", 1, 0.62, 0.14, 0.052, 0.028),
            RawCandidateSignal("v3", "a3", "music", "none", 1, 0.74, 0.09, 0.031, 0.014),
        ]
        rescaled_pool = [
            RawCandidateSignal("v1", "a1", "food", "none", 1, 85.0, 0.04, 0.00008, 0.004),
            RawCandidateSignal("v2", "a2", "tech", "none", 1, 62.0, 0.14, 0.00052, 0.028),
            RawCandidateSignal("v3", "a3", "music", "none", 1, 74.0, 0.09, 0.00031, 0.014),
        ]

        res_base = self.service.debias_and_fuse(base_pool, request_ts=1764828000.0)
        res_scaled = self.service.debias_and_fuse(rescaled_pool, request_ts=1764828000.0)

        for c_base, c_scaled in zip(res_base.candidates, res_scaled.candidates):
            self.assertAlmostEqual(c_base.debiased_score, c_scaled.debiased_score, places=12)
            self.assertEqual(c_base.channel_ranks, c_scaled.channel_ranks)

    def test_ips_position_weight_compensates_lower_logged_positions(self) -> None:
        """Lower logged positions receive smaller propensity and larger clipped IPS weight."""
        top_item = RawCandidateSignal("v_top", "a1", "food", "none", 1, 0.70, 0.08, 0.02, 0.01)
        deep_item = RawCandidateSignal("v_deep", "a2", "food", "none", 12, 0.70, 0.08, 0.02, 0.01)

        res = self.service.debias_and_fuse([top_item, deep_item], request_ts=1764828000.0)
        by_id = {c.item_id: c for c in res.candidates}

        self.assertLess(by_id["v_deep"].propensity, by_id["v_top"].propensity)
        self.assertGreater(by_id["v_deep"].ips_weight, by_id["v_top"].ips_weight)
        self.assertGreater(by_id["v_deep"].debiased_score, by_id["v_top"].debiased_score)

    def test_ips_weight_clipping_and_effective_sample_size(self) -> None:
        """Extreme deep positions are clipped to max_ips_weight and ESS stays bounded."""
        cfg = IpsDebiasConfig(position_decay_alpha=0.9, min_propensity=0.05, max_ips_weight=4.0)
        svc = IpsBiasCorrectorService(cfg)
        pool = [
            RawCandidateSignal("v1", "a1", "food", "none", 1, 0.6, 0.05, 0.01, 0.01),
            RawCandidateSignal("v2", "a2", "tech", "none", 500, 0.6, 0.05, 0.01, 0.01),
        ]
        res = svc.debias_and_fuse(pool, request_ts=1764828000.0)
        by_id = {c.item_id: c for c in res.candidates}

        self.assertLessEqual(by_id["v2"].ips_weight, 4.0)
        self.assertGreater(res.effective_sample_size, 1.0)
        self.assertLessEqual(res.effective_sample_size, 2.0)

    def test_padding_candidates_excluded_from_rank_fusion(self) -> None:
        """Padding placeholders do not distort valid candidates' channel ranks or SNIPS weights."""
        valid = [
            RawCandidateSignal("v1", "a1", "food", "none", 1, 0.80, 0.10, 0.03, 0.01),
            RawCandidateSignal("v2", "a2", "tech", "none", 2, 0.60, 0.06, 0.01, 0.005),
        ]
        pad = RawCandidateSignal(
            "pad_x", "pad", "pad", "none", 1, 999.0, 999.0, 999.0, 999.0, is_padding=True
        )

        res_clean = self.service.debias_and_fuse(valid, request_ts=1764828000.0)
        res_padded = self.service.debias_and_fuse(valid + [pad], request_ts=1764828000.0)

        self.assertAlmostEqual(
            res_clean.candidates[0].debiased_score,
            res_padded.candidates[0].debiased_score,
            places=12,
        )
        self.assertEqual(res_padded.candidates[2].debiased_score, 0.0)

    def test_duplicate_item_id_raises_validation_error(self) -> None:
        """Duplicate non-padding item_id in input mappings raises FeedValidationError."""
        rows = [
            {"item_id": "dup_1", "author_id": "a1", "finish_rate": 0.7},
            {"item_id": "dup_1", "author_id": "a2", "finish_rate": 0.6},
        ]
        with self.assertRaises(FeedValidationError):
            self.service.debias_from_dicts(rows, request_ts=1764828000.0)
        with self.assertRaises(FeedValidationError):
            self.service.debias_and_fuse([], request_ts=math.nan)


if __name__ == "__main__":
    unittest.main()
