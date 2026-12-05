"""Unit tests for M2 ctr_watchtime_scorer (TRAP-31 & TRAP-53)."""

from __future__ import annotations

import math
import unittest

from feed_diversity_arbiter.core import FeedValidationError
from feed_diversity_arbiter.ctr_watchtime_scorer import (
    CtrWatchtimeScorerService,
    MultiObjectiveInput,
    ScorerConfig,
)
from feed_diversity_arbiter.ips_bias_corrector import (
    IpsBiasCorrectorService,
    RawCandidateSignal,
)


class TestCtrWatchtimeScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CtrWatchtimeScorerService(ScorerConfig())

    def test_trap31_extreme_logits_plus_minus_500_stay_finite(self) -> None:
        """TRAP-31: Extreme logits ±500 and ±1000 never raise OverflowError or yield NaN/inf."""
        inputs = [
            MultiObjectiveInput("v_hi", "a1", "tech", "none", 500.0, 500.0, 0.90, 60.0),
            MultiObjectiveInput("v_lo", "a2", "food", "none", -500.0, -500.0, 0.10, 45.0),
            MultiObjectiveInput("v_huge", "a3", "music", "none", 1000.0, -1000.0, 0.50, 30.0),
        ]
        report = self.service.score_inputs(inputs)

        self.assertEqual(report.valid_count, 3)
        self.assertAlmostEqual(report.max_abs_logit_seen, 1000.0)
        for item in report.items:
            self.assertTrue(math.isfinite(item.ctr_prob))
            self.assertTrue(math.isfinite(item.watchtime_norm))
            self.assertTrue(math.isfinite(item.log_odds_fusion))
            self.assertTrue(math.isfinite(item.multi_obj_score))
            self.assertTrue(math.isfinite(item.batch_softmax_share))
        self.assertAlmostEqual(report.items[0].ctr_prob, 1.0, places=12)
        self.assertAlmostEqual(report.items[1].ctr_prob, 0.0, places=12)
        self.assertGreater(report.items[0].multi_obj_score, report.items[1].multi_obj_score)

    def test_trap53_single_vs_padded_batch_invariance(self) -> None:
        """TRAP-53: Scoring [x] singly equals scoring [x, pad(+999), pad(-999)] within 1e-12."""
        target = MultiObjectiveInput("v_target", "a1", "food", "none", 1.35, 0.72, 0.81, 48.0)
        pads = [
            MultiObjectiveInput("pad_1", "p", "p", "none", 999.0, 999.0, 1.0, 180.0, is_padding=True),
            MultiObjectiveInput("pad_2", "p", "p", "none", -999.0, -999.0, 0.0, 5.0, is_padding=True),
        ]

        single = self.service.score_single(target)
        padded_report = self.service.score_inputs([pads[0], target, pads[1]])
        in_batch = [item for item in padded_report.items if not item.is_padding][0]

        self.assertAlmostEqual(single.ctr_prob, in_batch.ctr_prob, places=12)
        self.assertAlmostEqual(single.watchtime_norm, in_batch.watchtime_norm, places=12)
        self.assertAlmostEqual(single.log_odds_fusion, in_batch.log_odds_fusion, places=12)
        self.assertAlmostEqual(single.multi_obj_score, in_batch.multi_obj_score, places=12)
        self.assertAlmostEqual(single.batch_softmax_share, in_batch.batch_softmax_share, places=12)
        self.assertEqual(padded_report.padding_count, 2)
        self.assertEqual(padded_report.items[0].batch_softmax_share, 0.0)

    def test_verify_padding_invariance_helper_multi_item(self) -> None:
        """Multi-item clean batch matches padded batch across both multi_obj_score and softmax."""
        valid = [
            MultiObjectiveInput("v1", "a1", "food", "none", 1.2, 0.9, 0.75, 40.0),
            MultiObjectiveInput("v2", "a2", "tech", "none", -0.3, 1.4, 0.60, 75.0),
        ]
        pads = [
            MultiObjectiveInput("p1", "pa", "pa", "none", 450.0, 450.0, 0.95, 120.0, is_padding=True),
        ]
        check = self.service.verify_padding_invariance(valid, pads)
        self.assertTrue(check["invariant"])
        self.assertLessEqual(check["max_score_diff"], 1e-12)
        self.assertLessEqual(check["max_softmax_diff"], 1e-12)

    def test_batch_softmax_sums_to_one_over_valid_only(self) -> None:
        """Softmax shares over valid items sum strictly to 1.0 even with interleaved padding."""
        items = [
            MultiObjectiveInput("v1", "a1", "food", "none", 0.5, 0.2, 0.5, 30.0),
            MultiObjectiveInput("p1", "pa", "pa", "none", 100.0, 100.0, 1.0, 90.0, is_padding=True),
            MultiObjectiveInput("v2", "a2", "tech", "none", 1.5, 1.2, 0.8, 60.0),
            MultiObjectiveInput("v3", "a3", "music", "none", -1.0, 0.4, 0.4, 50.0),
        ]
        report = self.service.score_inputs(items)
        valid_sum = sum(it.batch_softmax_share for it in report.valid_items())
        self.assertAlmostEqual(valid_sum, 1.0, places=12)

    def test_consumes_m1_debiased_candidates_contract(self) -> None:
        """M2 cleanly scores M1 DebiasedCandidate contracts with monotonic logit response."""
        m1 = IpsBiasCorrectorService()
        deb = m1.debias_and_fuse(
            [
                RawCandidateSignal("v1", "a1", "food", "none", 1, 0.8, 0.1, 0.03, 0.01, ctr_logit=2.0, watchtime_logit=1.5),
                RawCandidateSignal("v2", "a2", "tech", "none", 2, 0.5, 0.05, 0.01, 0.005, ctr_logit=-1.5, watchtime_logit=-0.8),
            ],
            request_ts=1764828000.0,
        )
        report = self.service.score_debiased_candidates(deb.candidates)
        self.assertEqual(report.valid_count, 2)
        self.assertGreater(report.items[0].multi_obj_score, report.items[1].multi_obj_score)

    def test_non_finite_logit_and_invalid_temperature_rejected(self) -> None:
        """NaN/inf logits or non-positive temperature raise FeedValidationError."""
        bad_item = MultiObjectiveInput("v_nan", "a1", "food", "none", float("nan"), 0.5, 0.5, 30.0)
        with self.assertRaises(FeedValidationError):
            self.service.score_inputs([bad_item])

        bad_svc = CtrWatchtimeScorerService(ScorerConfig(temperature=0.0))
        ok_item = MultiObjectiveInput("v_ok", "a1", "food", "none", 0.5, 0.5, 0.5, 30.0)
        with self.assertRaises(FeedValidationError):
            bad_svc.score_inputs([ok_item])


if __name__ == "__main__":
    unittest.main()
