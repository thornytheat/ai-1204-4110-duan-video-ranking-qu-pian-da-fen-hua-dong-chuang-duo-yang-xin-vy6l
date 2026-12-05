"""Public data contracts for M6 cold-start creator slot conservation and boosting."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class ColdBoostConfig:
    """Budget ratio, slot bounds, and exact Decimal tier weights for cold creators."""

    cold_slot_ratio: Decimal = Decimal("0.20")
    min_cold_slots: int = 1
    max_cold_slots: int = 3
    earliest_slot_index: int = 2
    tier_weights: dict[str, Decimal] = field(
        default_factory=lambda: {
            "new_rising": Decimal("0.50"),
            "niche_quality": Decimal("0.30"),
            "regional_fresh": Decimal("0.20"),
        }
    )

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> ColdBoostConfig:
        raw_weights = raw.get("tier_weights") or {
            "new_rising": "0.50",
            "niche_quality": "0.30",
            "regional_fresh": "0.20",
        }
        parsed_weights = {str(k): Decimal(str(v)) for k, v in raw_weights.items()}
        return cls(
            cold_slot_ratio=Decimal(str(raw.get("cold_slot_ratio", "0.20"))),
            min_cold_slots=int(raw.get("min_cold_slots", 1)),
            max_cold_slots=int(raw.get("max_cold_slots", 3)),
            earliest_slot_index=int(raw.get("earliest_slot_index", 2)),
            tier_weights=parsed_weights,
        )


@dataclass(frozen=True)
class ColdCreatorCandidate:
    """Eligible cold-start creator video competing for guaranteed exposure slots."""

    item_id: str
    author_id: str
    primary_category: str
    topic_id: str
    creator_tier: str
    effective_score: float
    debiased_score: float = 0.0
    multi_obj_score: float = 0.0
    decay_multiplier: float = 1.0
    fatigue_multiplier: float = 1.0
    tags: tuple[str, ...] = ()
    relevance_label: float = 0.0


@dataclass(frozen=True)
class TierQuotaSlice:
    """Conserved integer slot allocation for a single cold-creator tier."""

    tier: str
    weight: str
    exact_quota: str
    allocated_slots: int
    available_candidates: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "weight": self.weight,
            "exact_quota": self.exact_quota,
            "allocated_slots": self.allocated_slots,
            "available_candidates": self.available_candidates,
        }


@dataclass(frozen=True)
class ColdSlotAllocationPlan:
    """Full conserved allocation result across tiers and selected cold-creator items."""

    user_segment: str
    target_cold_budget: int
    total_allocated_slots: int
    conservation_verified: bool
    tier_slices: tuple[TierQuotaSlice, ...]
    selected_items: tuple[ColdCreatorCandidate, ...]
    target_positions: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_segment": self.user_segment,
            "target_cold_budget": self.target_cold_budget,
            "total_allocated_slots": self.total_allocated_slots,
            "conservation_verified": self.conservation_verified,
            "tier_slices": [sl.to_dict() for sl in self.tier_slices],
            "selected_item_ids": [it.item_id for it in self.selected_items],
            "target_positions": list(self.target_positions),
        }


@dataclass(frozen=True)
class CreatorLedgerEntry:
    """SQLite WAL persisted creator cold-start quota ledger row."""

    creator_id: str
    tier: str
    user_segment: str
    allocated_slots: int
    consumed_slots: int
    last_grant_ts: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "creator_id": self.creator_id,
            "tier": self.tier,
            "user_segment": self.user_segment,
            "allocated_slots": self.allocated_slots,
            "consumed_slots": self.consumed_slots,
            "last_grant_ts": self.last_grant_ts,
        }
