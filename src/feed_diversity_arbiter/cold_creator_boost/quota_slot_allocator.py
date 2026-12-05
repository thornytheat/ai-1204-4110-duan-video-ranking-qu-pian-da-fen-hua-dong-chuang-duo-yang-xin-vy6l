"""Largest-remainder (Hamilton) integer slot conservation (TRAP-24) for cold creators."""

from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
import math
from typing import Mapping, Sequence

from ..core import QuotaAllocationError
from .contracts import (
    ColdBoostConfig,
    ColdCreatorCandidate,
    ColdSlotAllocationPlan,
    TierQuotaSlice,
)


def compute_cold_budget(slate_size: int, available_cold_count: int, config: ColdBoostConfig) -> int:
    """Compute bounded integer cold-creator slot budget using exact Decimal arithmetic."""
    if slate_size <= 0 or available_cold_count <= 0:
        return 0
    if config.cold_slot_ratio < Decimal("0") or config.cold_slot_ratio > Decimal("1"):
        raise QuotaAllocationError("cold_slot_ratio must lie in [0, 1]")
    raw_slots = int((Decimal(slate_size) * config.cold_slot_ratio).to_integral_value(rounding=ROUND_HALF_UP))
    bounded = max(config.min_cold_slots, min(config.max_cold_slots, raw_slots))
    return min(bounded, slate_size, available_cold_count)


def allocate_largest_remainder_slots(
    total_slots: int,
    tier_weights: Mapping[str, Decimal],
    tier_capacities: Mapping[str, int] | None = None,
) -> tuple[dict[str, int], dict[str, Decimal]]:
    """TRAP-24: Largest-remainder (Hamilton) allocation conserving exact integer slot sum.

    Uses Decimal arithmetic so sum(allocated.values()) == min(total_slots, sum(capacities))
    without float rounding loss or overflow. Deterministic tie-breaking sorts by
    (-remainder, -weight, tier_name).
    """
    if total_slots < 0:
        raise QuotaAllocationError("total_slots must be non-negative")
    if not tier_weights:
        if total_slots > 0:
            raise QuotaAllocationError("tier_weights cannot be empty when total_slots > 0")
        return {}, {}

    cleaned_weights: dict[str, Decimal] = {}
    for tier, raw_w in tier_weights.items():
        w = Decimal(str(raw_w))
        if w < Decimal("0"):
            raise QuotaAllocationError(f"Negative tier weight for {tier}: {w}")
        cleaned_weights[tier] = w

    if total_slots == 0:
        return {tier: 0 for tier in cleaned_weights}, {tier: Decimal("0") for tier in cleaned_weights}

    weight_sum = sum(cleaned_weights.values(), Decimal("0"))
    if weight_sum <= Decimal("0"):
        raise QuotaAllocationError("Sum of tier_weights must be positive")

    capacities: dict[str, int] = {}
    for tier in cleaned_weights:
        if tier_capacities is None:
            capacities[tier] = total_slots
        else:
            capacities[tier] = max(0, int(tier_capacities.get(tier, 0)))

    effective_budget = min(total_slots, sum(capacities.values()))
    allocated = {tier: 0 for tier in cleaned_weights}
    exact_quotas = {
        tier: (Decimal(effective_budget) * cleaned_weights[tier]) / weight_sum
        for tier in cleaned_weights
    }

    if effective_budget == 0:
        return allocated, exact_quotas

    remaining = effective_budget
    active_tiers = {tier for tier, cap in capacities.items() if cap > 0 and cleaned_weights[tier] > Decimal("0")}
    if not active_tiers:
        active_tiers = {tier for tier, cap in capacities.items() if cap > 0}

    # Iteratively apply Hamilton method while respecting per-tier capacity ceilings
    while remaining > 0 and active_tiers:
        active_w_sum = sum((cleaned_weights[t] for t in active_tiers), Decimal("0"))
        if active_w_sum <= Decimal("0"):
            active_w_sum = Decimal(len(active_tiers))
            local_weights = {t: Decimal("1") for t in active_tiers}
        else:
            local_weights = {t: cleaned_weights[t] for t in active_tiers}

        quotas = {
            t: (Decimal(remaining) * local_weights[t]) / active_w_sum
            for t in active_tiers
        }
        floors = {
            t: min(
                capacities[t] - allocated[t],
                int(quotas[t].to_integral_value(rounding=ROUND_FLOOR)),
            )
            for t in active_tiers
        }
        granted = sum(floors.values())
        for t, add_n in floors.items():
            allocated[t] += add_n
        remaining -= granted

        # Distribute leftover integer remainder slots by largest fractional part
        if remaining > 0:
            remainders = sorted(
                (t for t in active_tiers if allocated[t] < capacities[t]),
                key=lambda t: (
                    -(quotas[t] - Decimal(floors[t])),
                    -local_weights[t],
                    t,
                ),
            )
            if not remainders:
                break
            for t in remainders:
                if remaining <= 0:
                    break
                if allocated[t] < capacities[t]:
                    allocated[t] += 1
                    remaining -= 1

        active_tiers = {t for t in active_tiers if allocated[t] < capacities[t]}

    if sum(allocated.values()) != effective_budget:
        raise QuotaAllocationError(
            f"Slot conservation violated: allocated {sum(allocated.values())} != {effective_budget}"
        )
    return allocated, exact_quotas


def compute_guaranteed_positions(
    slate_size: int,
    slot_count: int,
    earliest_slot_index: int,
) -> tuple[int, ...]:
    """Spread guaranteed cold-creator slots evenly across [earliest_slot_index, slate_size)."""
    if slot_count <= 0 or slate_size <= 0:
        return ()
    start = max(0, min(earliest_slot_index, slate_size - 1))
    available_span = slate_size - start
    if slot_count >= available_span:
        return tuple(range(slate_size - slot_count, slate_size))
    step = available_span / float(slot_count)
    positions: list[int] = []
    for idx in range(slot_count):
        pos = min(slate_size - 1, start + int(math.floor(idx * step)))
        while pos in positions and pos + 1 < slate_size:
            pos += 1
        positions.append(pos)
    return tuple(sorted(set(positions))[:slot_count])
