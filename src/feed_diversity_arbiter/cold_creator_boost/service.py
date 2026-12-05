"""SQLite WAL service facade for M6 cold-start creator slot allocation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..author_window_cap.contracts import AuthorCapConfig
from ..core import SlateDatabase
from .contracts import (
    ColdBoostConfig,
    ColdCreatorCandidate,
    ColdSlotAllocationPlan,
    CreatorLedgerEntry,
    TierQuotaSlice,
)
from .quota_slot_allocator import (
    allocate_largest_remainder_slots,
    compute_cold_budget,
    compute_guaranteed_positions,
)


class ColdCreatorBoostService:
    """Allocates conserved cold-creator slots and persists creator ledger balances in SQLite WAL."""

    def __init__(self, db: SlateDatabase, config: ColdBoostConfig | None = None) -> None:
        self.db = db
        self.config = config or ColdBoostConfig()

    @classmethod
    def from_config_dict(cls, db: SlateDatabase, raw_cfg: Mapping[str, Any]) -> ColdCreatorBoostService:
        section = dict(raw_cfg.get("cold_creator_boost", raw_cfg))
        return cls(db=db, config=ColdBoostConfig.from_mapping(section))

    def load_creator_consumption(self, user_segment: str) -> dict[str, int]:
        """Return historical consumed cold slots per creator_id within a user segment."""
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT creator_id, consumed_slots
                FROM creator_quota_ledger
                WHERE user_segment = ?
                """,
                (user_segment,),
            ).fetchall()
        return {str(row["creator_id"]): int(row["consumed_slots"]) for row in rows}

    def list_ledger(self, user_segment: str | None = None) -> list[CreatorLedgerEntry]:
        with self.db.connect() as conn:
            if user_segment:
                rows = conn.execute(
                    """
                    SELECT creator_id, tier, user_segment, allocated_slots, consumed_slots, last_grant_ts
                    FROM creator_quota_ledger
                    WHERE user_segment = ?
                    ORDER BY consumed_slots DESC, creator_id ASC
                    """,
                    (user_segment,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT creator_id, tier, user_segment, allocated_slots, consumed_slots, last_grant_ts
                    FROM creator_quota_ledger
                    ORDER BY user_segment ASC, consumed_slots DESC, creator_id ASC
                    """
                ).fetchall()
        return [
            CreatorLedgerEntry(
                creator_id=str(row["creator_id"]),
                tier=str(row["tier"]),
                user_segment=str(row["user_segment"]),
                allocated_slots=int(row["allocated_slots"]),
                consumed_slots=int(row["consumed_slots"]),
                last_grant_ts=float(row["last_grant_ts"]),
            )
            for row in rows
        ]

    def plan_allocation(
        self,
        cold_candidates: Sequence[ColdCreatorCandidate],
        *,
        slate_size: int,
        user_segment: str,
        already_selected_item_ids: set[str] | None = None,
        author_cap_config: AuthorCapConfig | None = None,
    ) -> ColdSlotAllocationPlan:
        """Compute TRAP-24 conserved tier quotas and choose fair under-served cold creators."""
        already_selected = already_selected_item_ids or set()
        prior_consumed = self.load_creator_consumption(user_segment)

        by_tier: dict[str, list[ColdCreatorCandidate]] = {}
        for cand in cold_candidates:
            if cand.item_id in already_selected:
                continue
            tier = cand.creator_tier if cand.creator_tier in self.config.tier_weights else "new_rising"
            by_tier.setdefault(tier, []).append(cand)

        for tier in by_tier:
            # Prefer creators with lower historical consumption, breaking ties by score then item_id
            by_tier[tier].sort(
                key=lambda c: (prior_consumed.get(c.author_id, 0), -c.effective_score, c.item_id)
            )

        eligible_total = sum(len(v) for v in by_tier.values())
        budget = compute_cold_budget(slate_size, eligible_total, self.config)
        capacities = {tier: len(by_tier.get(tier, ())) for tier in self.config.tier_weights}
        allocated_map, exact_map = allocate_largest_remainder_slots(
            budget,
            self.config.tier_weights,
            capacities,
        )

        selected: list[ColdCreatorCandidate] = []
        used_authors: set[str] = set()
        min_gap = author_cap_config.min_author_slot_gap if author_cap_config else 1

        for tier in sorted(self.config.tier_weights):
            quota = allocated_map.get(tier, 0)
            pool = by_tier.get(tier, [])
            picked_for_tier = 0
            for cand in pool:
                if picked_for_tier >= quota:
                    break
                if min_gap > 0 and cand.author_id in used_authors:
                    continue
                selected.append(cand)
                used_authors.add(cand.author_id)
                picked_for_tier += 1

        slices = tuple(
            TierQuotaSlice(
                tier=tier,
                weight=str(self.config.tier_weights[tier]),
                exact_quota=str(exact_map.get(tier, 0)),
                allocated_slots=allocated_map.get(tier, 0),
                available_candidates=capacities.get(tier, 0),
            )
            for tier in sorted(self.config.tier_weights)
        )
        positions = compute_guaranteed_positions(
            slate_size,
            len(selected),
            self.config.earliest_slot_index,
        )
        total_alloc = sum(allocated_map.values())
        return ColdSlotAllocationPlan(
            user_segment=user_segment,
            target_cold_budget=budget,
            total_allocated_slots=total_alloc,
            conservation_verified=(total_alloc == budget),
            tier_slices=slices,
            selected_items=tuple(selected),
            target_positions=positions,
        )

    def commit_grants(
        self,
        granted_items: Sequence[ColdCreatorCandidate],
        *,
        user_segment: str,
        grant_ts: float,
    ) -> int:
        """Persist cold-start creator slot grants and consumption in SQLite WAL."""
        if not granted_items:
            return 0
        with self.db.transaction() as conn:
            for item in granted_items:
                tier = item.creator_tier if item.creator_tier in self.config.tier_weights else "new_rising"
                conn.execute(
                    """
                    INSERT INTO creator_quota_ledger (
                        creator_id, tier, user_segment, allocated_slots, consumed_slots, last_grant_ts
                    ) VALUES (?, ?, ?, 1, 1, ?)
                    ON CONFLICT(creator_id, user_segment) DO UPDATE SET
                        tier = excluded.tier,
                        allocated_slots = creator_quota_ledger.allocated_slots + 1,
                        consumed_slots = creator_quota_ledger.consumed_slots + 1,
                        last_grant_ts = excluded.last_grant_ts
                    """,
                    (item.author_id, tier, user_segment, grant_ts),
                )
        return len(granted_items)
