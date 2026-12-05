"""Sliding-window MMR diversification and TRAP-43 empty/zero-positive safe metrics."""

from __future__ import annotations

import math
from typing import Callable, Sequence

from ..core import FeedValidationError
from .contracts import (
    MmrCandidate,
    MmrConfig,
    MmrRerankResult,
    RankedSlateEntry,
    SlateQualityMetrics,
)


def validate_mmr_config(config: MmrConfig) -> None:
    if not (0.0 <= config.lambda_relevance <= 1.0):
        raise FeedValidationError("lambda_relevance must lie in [0.0, 1.0]")
    if config.sliding_window_size < 1:
        raise FeedValidationError("sliding_window_size must be >= 1")
    if config.max_same_category_in_window < 1:
        raise FeedValidationError("max_same_category_in_window must be >= 1")
    if config.max_consecutive_same_category < 1:
        raise FeedValidationError("max_consecutive_same_category must be >= 1")


def compute_item_similarity(left: MmrCandidate | RankedSlateEntry, right: MmrCandidate | RankedSlateEntry) -> float:
    """Compute bounded [0, 1] similarity combining primary category, topic, and tag Jaccard."""
    cat_sim = 1.0 if left.primary_category == right.primary_category else 0.0
    topic_sim = (
        1.0
        if (left.topic_id and left.topic_id != "none" and left.topic_id == right.topic_id)
        else 0.0
    )
    tags_l = set(left.tags)
    tags_r = set(right.tags)
    if tags_l or tags_r:
        union_len = len(tags_l | tags_r)
        tag_sim = len(tags_l & tags_r) / union_len if union_len > 0 else 0.0
    else:
        tag_sim = 0.0
    return max(0.0, min(1.0, 0.55 * cat_sim + 0.20 * topic_sim + 0.25 * tag_sim))


def _category_window_ok(
    selected: Sequence[RankedSlateEntry],
    candidate_category: str,
    config: MmrConfig,
    *,
    enforce_consecutive: bool,
    enforce_window_cap: bool,
) -> bool:
    if enforce_consecutive and selected:
        streak = 0
        for item in reversed(selected):
            if item.primary_category == candidate_category:
                streak += 1
            else:
                break
        if streak >= config.max_consecutive_same_category:
            return False

    if enforce_window_cap and config.sliding_window_size > 1:
        tail = selected[-(config.sliding_window_size - 1):]
        in_window = sum(1 for item in tail if item.primary_category == candidate_category)
        if in_window >= config.max_same_category_in_window:
            return False
    return True


def compute_safe_slate_metrics(
    entries: Sequence[RankedSlateEntry],
    all_pool: Sequence[MmrCandidate],
    sliding_window_size: int,
) -> SlateQualityMetrics:
    """TRAP-43: Compute NDCG@K, ILAD, entropy, and Gini safely on empty or zero-positive pools."""
    if not all_pool or not entries:
        return SlateQualityMetrics(
            ndcg_at_k=0.0,
            ilad_score=0.0,
            category_entropy=0.0,
            gini_category=0.0,
            unique_categories=0,
            unique_authors=0,
            max_window_category_count=0,
            metric_status="empty_pool",
        )

    k = len(entries)
    dcg = 0.0
    for idx, entry in enumerate(entries):
        gain = max(0.0, float(entry.relevance_label))
        if gain > 0.0:
            dcg += (math.pow(2.0, gain) - 1.0) / math.log2(idx + 2.0)

    ideal_gains = sorted((max(0.0, float(c.relevance_label)) for c in all_pool), reverse=True)[:k]
    idcg = 0.0
    for idx, gain in enumerate(ideal_gains):
        if gain > 0.0:
            idcg += (math.pow(2.0, gain) - 1.0) / math.log2(idx + 2.0)

    if idcg <= 0.0:
        ndcg = 0.0
        status = "zero_positive"
    else:
        ndcg = max(0.0, min(1.0, dcg / idcg))
        status = "ok"

    # Intra-List Average Distance (ILAD)
    if k < 2:
        ilad = 0.0
    else:
        dist_sum = 0.0
        pair_count = 0
        for i in range(k):
            for j in range(i + 1, k):
                dist_sum += 1.0 - compute_item_similarity(entries[i], entries[j])
                pair_count += 1
        ilad = dist_sum / pair_count if pair_count > 0 else 0.0

    # Category entropy & Gini coefficient
    cat_counts: dict[str, int] = {}
    author_set: set[str] = set()
    for entry in entries:
        cat_counts[entry.primary_category] = cat_counts.get(entry.primary_category, 0) + 1
        author_set.add(entry.author_id)

    entropy = 0.0
    for count in cat_counts.values():
        prob = count / k
        if prob > 0.0:
            entropy -= prob * math.log2(prob)

    sorted_counts = sorted(cat_counts.values())
    n_cats = len(sorted_counts)
    if n_cats <= 1:
        gini = 0.0
    else:
        weighted_sum = sum((idx + 1) * val for idx, val in enumerate(sorted_counts))
        gini = (2.0 * weighted_sum) / (n_cats * k) - (n_cats + 1.0) / n_cats
        gini = max(0.0, min(1.0, gini))

    max_win_cat = 0
    win = max(1, sliding_window_size)
    for start in range(k):
        window_slice = entries[start : start + win]
        local_counts: dict[str, int] = {}
        for item in window_slice:
            local_counts[item.primary_category] = local_counts.get(item.primary_category, 0) + 1
        max_win_cat = max(max_win_cat, max(local_counts.values(), default=0))

    return SlateQualityMetrics(
        ndcg_at_k=ndcg,
        ilad_score=ilad,
        category_entropy=entropy,
        gini_category=gini,
        unique_categories=n_cats,
        unique_authors=len(author_set),
        max_window_category_count=max_win_cat,
        metric_status=status,
    )


def run_sliding_window_mmr(
    candidates: Sequence[MmrCandidate],
    *,
    slate_size: int,
    config: MmrConfig,
    spacing_predicate: Callable[[list[str], list[str], MmrCandidate, dict[str, int]], bool] | None = None,
) -> MmrRerankResult:
    """Greedily construct a diversified slate under MMR + sliding-window + spacing rules."""
    validate_mmr_config(config)
    if slate_size <= 0 or not candidates:
        metrics = compute_safe_slate_metrics([], candidates, config.sliding_window_size)
        return MmrRerankResult(
            entries=(),
            metrics=metrics,
            relaxed_slots=0,
            dropped_candidates=len(candidates),
        )

    remaining: list[MmrCandidate] = sorted(
        candidates,
        key=lambda c: (-c.effective_score, c.item_id),
    )
    selected: list[RankedSlateEntry] = []
    selected_authors: list[str] = []
    selected_topics: list[str] = []
    in_slate_author_counts: dict[str, int] = {}
    relaxed_slots = 0

    target_k = min(slate_size, len(remaining))
    lam = config.lambda_relevance

    # Tiered constraint relaxation avoids empty output under degenerate spam pools
    constraint_tiers = (
        (True, True, True, False),
        (True, False, True, True),
        (False, False, True, True),
        (False, False, False, True),
    )

    while len(selected) < target_k and remaining:
        active_window = selected[-config.sliding_window_size :] if selected else []
        chosen_idx: int | None = None
        chosen_mmr = float("-inf")
        chosen_penalty = 0.0
        chosen_relaxed = False

        for enforce_win, enforce_consec, enforce_spacing, is_relaxed in constraint_tiers:
            best_idx: int | None = None
            best_mmr = float("-inf")
            best_pen = 0.0

            for idx, cand in enumerate(remaining):
                if not _category_window_ok(
                    selected,
                    cand.primary_category,
                    config,
                    enforce_consecutive=enforce_consec,
                    enforce_window_cap=enforce_win,
                ):
                    continue
                if enforce_spacing and spacing_predicate is not None:
                    if not spacing_predicate(selected_authors, selected_topics, cand, in_slate_author_counts):
                        continue

                max_sim = max(
                    (compute_item_similarity(cand, prev) for prev in active_window),
                    default=0.0,
                )
                mmr_val = lam * cand.effective_score - (1.0 - lam) * max_sim
                if (
                    best_idx is None
                    or mmr_val > best_mmr + 1e-12
                    or (math.isclose(mmr_val, best_mmr, abs_tol=1e-12) and cand.item_id < remaining[best_idx].item_id)
                ):
                    best_idx = idx
                    best_mmr = mmr_val
                    best_pen = (1.0 - lam) * max_sim

            if best_idx is not None:
                chosen_idx = best_idx
                chosen_mmr = best_mmr
                chosen_penalty = best_pen
                chosen_relaxed = is_relaxed
                break

        if chosen_idx is None:
            break

        cand = remaining.pop(chosen_idx)
        if chosen_relaxed:
            relaxed_slots += 1
        entry = RankedSlateEntry(
            rank_pos=len(selected),
            item_id=cand.item_id,
            author_id=cand.author_id,
            primary_category=cand.primary_category,
            topic_id=cand.topic_id,
            debiased_score=cand.debiased_score,
            multi_obj_score=cand.multi_obj_score,
            decay_multiplier=cand.decay_multiplier,
            fatigue_multiplier=cand.fatigue_multiplier,
            mmr_score=chosen_mmr,
            redundancy_penalty=chosen_penalty,
            effective_score=cand.effective_score,
            tags=cand.tags,
            is_cold_creator=cand.is_cold_creator,
            creator_tier=cand.creator_tier,
            relevance_label=cand.relevance_label,
            relaxed_constraint=chosen_relaxed,
        )
        selected.append(entry)
        selected_authors.append(cand.author_id)
        selected_topics.append(cand.topic_id)
        in_slate_author_counts[cand.author_id] = in_slate_author_counts.get(cand.author_id, 0) + 1

    metrics = compute_safe_slate_metrics(selected, candidates, config.sliding_window_size)
    return MmrRerankResult(
        entries=tuple(selected),
        metrics=metrics,
        relaxed_slots=relaxed_slots,
        dropped_candidates=len(remaining),
    )
