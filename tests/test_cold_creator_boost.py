"""Unit tests for M6 cold_creator_boost (TRAP-24 largest-remainder integer slot conservation)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

from feed_diversity_arbiter.cold_creator_boost import (
    ColdBoostConfig,
    ColdCreatorBoostService,
    ColdCreatorCandidate,
)
from feed_diversity_arbiter.core import QuotaAllocationError, SlateDatabase


class TestColdCreatorBoost(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = SlateDatabase(Path(self._tmp.name) / "cold.sqlite3")
        self.config = ColdBoostConfig(
            cold_slot_ratio=Decimal("0.30"),
            min_cold_slots=1,
            max_cold_slots=5,
            earliest_slot_index=2,
            tier_weights={
                "new_rising": Decimal("0.3333333"),
                "niche_quality": Decimal("0.3333333"),
                "regional_fresh": Decimal("0.3333334"),
            },
        )
        self.service = ColdCreatorBoostService(self.db, self.config)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_trap24_largest_remainder_exact_slot_conservation_three_equal_tiers(self) -> None:
        """TRAP-24: Splitting 5 slots across 1/3 weights conserves sum(allocated)==5 exactly."""
        pool = [
            ColdCreatorCandidate(f"nr_{i}", f"anr_{i}", "food", "none", "new_rising", 0.7 - i * 0.01)
            for i in range(3)
        ] + [
            ColdCreatorCandidate(f"nq_{i}", f"anq_{i}", "tech", "none", "niche_quality", 0.7 - i * 0.01)
            for i in range(3)
        ] + [
            ColdCreatorCandidate(f"rf_{i}", f"arf_{i}", "travel", "none", "regional_fresh", 0.7 - i * 0.01)
            for i in range(3)
        ]
        # slate_size=17 * 0.30 = 5.1 -> 5 slots
        plan = self.service.plan_allocation(pool, slate_size=17, user_segment="seg_a")
        self.assertTrue(plan.conservation_verified)
        self.assertEqual(plan.target_cold_budget, 5)
        self.assertEqual(plan.total_allocated_slots, 5)
        self.assertEqual(sum(s.allocated_slots for s in plan.tier_slices), 5)
        self.assertEqual(len(plan.selected_items), 5)

    def test_trap24_capacity_shortfall_redistributes_without_losing_slots(self) -> None:
        """TRAP-24: When one tier lacks candidates, leftover slots redistribute conserving total budget."""
        cfg = ColdBoostConfig(
            cold_slot_ratio=Decimal("0.40"),
            min_cold_slots=1,
            max_cold_slots=4,
            earliest_slot_index=1,
            tier_weights={
                "new_rising": Decimal("0.60"),
                "niche_quality": Decimal("0.25"),
                "regional_fresh": Decimal("0.15"),
            },
        )
        svc = ColdCreatorBoostService(self.db, cfg)
        # new_rising has only 1 candidate even though its raw quota is 2.4; others absorb remainder
        pool = [
            ColdCreatorCandidate("nr_1", "a_nr1", "food", "none", "new_rising", 0.80),
            ColdCreatorCandidate("nq_1", "a_nq1", "tech", "none", "niche_quality", 0.78),
            ColdCreatorCandidate("nq_2", "a_nq2", "tech", "none", "niche_quality", 0.75),
            ColdCreatorCandidate("rf_1", "a_rf1", "music", "none", "regional_fresh", 0.72),
            ColdCreatorCandidate("rf_2", "a_rf2", "music", "none", "regional_fresh", 0.70),
        ]
        plan = svc.plan_allocation(pool, slate_size=10, user_segment="seg_cap")
        self.assertTrue(plan.conservation_verified)
        self.assertEqual(plan.target_cold_budget, 4)
        self.assertEqual(plan.total_allocated_slots, 4)
        by_tier = {s.tier: s.allocated_slots for s in plan.tier_slices}
        self.assertEqual(by_tier["new_rising"], 1)
        self.assertEqual(by_tier["niche_quality"] + by_tier["regional_fresh"], 3)

    def test_persisted_ledger_rotates_grants_to_underserved_cold_creators(self) -> None:
        """Committing grants to SQLite WAL causes subsequent plans to favor unserved creators."""
        cfg = ColdBoostConfig(
            cold_slot_ratio=Decimal("0.20"),
            min_cold_slots=1,
            max_cold_slots=1,
            tier_weights={"new_rising": Decimal("1.0")},
        )
        svc = ColdCreatorBoostService(self.db, cfg)
        pool = [
            ColdCreatorCandidate("c1", "creator_top", "food", "none", "new_rising", 0.90),
            ColdCreatorCandidate("c2", "creator_second", "tech", "none", "new_rising", 0.82),
        ]
        first_plan = svc.plan_allocation(pool, slate_size=5, user_segment="evening")
        self.assertEqual(first_plan.selected_items[0].author_id, "creator_top")
        svc.commit_grants(first_plan.selected_items, user_segment="evening", grant_ts=1000.0)

        second_plan = svc.plan_allocation(pool, slate_size=5, user_segment="evening")
        self.assertEqual(second_plan.selected_items[0].author_id, "creator_second")

        ledger = svc.list_ledger("evening")
        self.assertEqual(len(ledger), 1)
        self.assertEqual(ledger[0].consumed_slots, 1)

    def test_empty_cold_pool_returns_zero_budget_cleanly(self) -> None:
        """Empty cold candidate pool produces zero budget with conservation_verified=True."""
        plan = self.service.plan_allocation([], slate_size=10, user_segment="empty_seg")
        self.assertEqual(plan.target_cold_budget, 0)
        self.assertEqual(plan.total_allocated_slots, 0)
        self.assertTrue(plan.conservation_verified)
        self.assertEqual(plan.target_positions, ())

    def test_target_positions_respect_earliest_slot_and_bounds(self) -> None:
        """Guaranteed cold slots start at or after earliest_slot_index and stay within slate."""
        pool = [
            ColdCreatorCandidate(f"k_{i}", f"ak_{i}", "food", "none", "new_rising", 0.6 + i * 0.01)
            for i in range(4)
        ]
        plan = self.service.plan_allocation(pool, slate_size=10, user_segment="pos_seg")
        self.assertEqual(len(plan.target_positions), len(plan.selected_items))
        for pos in plan.target_positions:
            self.assertGreaterEqual(pos, self.config.earliest_slot_index)
            self.assertLess(pos, 10)

    def test_invalid_ratio_or_negative_weight_raises_quota_error(self) -> None:
        """Invalid cold_slot_ratio or negative tier weight raises QuotaAllocationError."""
        bad_ratio_svc = ColdCreatorBoostService(
            self.db, ColdBoostConfig(cold_slot_ratio=Decimal("1.5"))
        )
        pool = [ColdCreatorCandidate("k1", "ak1", "food", "none", "new_rising", 0.7)]
        with self.assertRaises(QuotaAllocationError):
            bad_ratio_svc.plan_allocation(pool, slate_size=5, user_segment="bad")

        bad_weight_svc = ColdCreatorBoostService(
            self.db,
            ColdBoostConfig(tier_weights={"new_rising": Decimal("-0.5")}),
        )
        with self.assertRaises(QuotaAllocationError):
            bad_weight_svc.plan_allocation(pool, slate_size=5, user_segment="bad")


if __name__ == "__main__":
    unittest.main()
