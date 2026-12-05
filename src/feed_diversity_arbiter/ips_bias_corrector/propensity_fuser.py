"""IPS propensity debiasing, causal leakage guard (TRAP-42), and rank fusion (TRAP-50)."""

from __future__ import annotations

import math
from typing import Sequence

from ..core import FeedValidationError
from .contracts import (
    DebiasedCandidate,
    EngagementEvent,
    IpsDebiasBatchResult,
    IpsDebiasConfig,
    RawCandidateSignal,
)

SIGNAL_CHANNELS = ("finish_rate", "like_rate", "share_rate", "comment_rate")


def position_propensity(position: int, alpha: float, min_propensity: float) -> float:
    """Compute examination propensity p(pos) = max(min_propensity, pos^(-alpha))."""
    safe_pos = max(1, int(position))
    raw_p = math.pow(float(safe_pos), -alpha)
    return max(min_propensity, min(1.0, raw_p))


def clipped_ips_weight(propensity: float, max_ips_weight: float) -> float:
    """Compute clipped inverse propensity weight 1 / p(pos) bounded by max_ips_weight."""
    if propensity <= 0.0:
        raise FeedValidationError("Position propensity must be positive")
    return min(max_ips_weight, 1.0 / propensity)


def filter_causal_events(
    events: Sequence[EngagementEvent],
    request_ts: float,
) -> tuple[list[EngagementEvent], int]:
    """TRAP-42: Drop any event with event_ts >= request_ts or marked post-impression."""
    causal: list[EngagementEvent] = []
    dropped = 0
    for event in events:
        if event.is_post_impression or event.event_ts >= request_ts:
            dropped += 1
            continue
        causal.append(event)
    return causal, dropped


def _aggregate_causal_signals(
    candidate: RawCandidateSignal,
    causal_events: Sequence[EngagementEvent],
    config: IpsDebiasConfig,
) -> tuple[dict[str, float], float, float]:
    """Blend pre-request IPS-weighted event averages with candidate prior signals."""
    base_prop = position_propensity(
        candidate.logged_position,
        config.position_decay_alpha,
        config.min_propensity,
    )
    base_ips = clipped_ips_weight(base_prop, config.max_ips_weight)
    prior_signals = {
        "finish_rate": max(0.0, float(candidate.finish_rate)),
        "like_rate": max(0.0, float(candidate.like_rate)),
        "share_rate": max(0.0, float(candidate.share_rate)),
        "comment_rate": max(0.0, float(candidate.comment_rate)),
    }
    if not causal_events:
        return (
            {ch: prior_signals[ch] * base_ips for ch in SIGNAL_CHANNELS},
            base_prop,
            base_ips,
        )

    weighted_sums = {ch: 0.0 for ch in SIGNAL_CHANNELS}
    total_weight = 0.0
    prop_sum = 0.0
    for ev in causal_events:
        ev_prop = position_propensity(
            ev.shown_position,
            config.position_decay_alpha,
            config.min_propensity,
        )
        ev_w = clipped_ips_weight(ev_prop, config.max_ips_weight)
        weighted_sums["finish_rate"] += max(0.0, float(ev.finish_rate)) * ev_w
        weighted_sums["like_rate"] += max(0.0, float(ev.like_rate)) * ev_w
        weighted_sums["share_rate"] += max(0.0, float(ev.share_rate)) * ev_w
        weighted_sums["comment_rate"] += max(0.0, float(ev.comment_rate)) * ev_w
        total_weight += ev_w
        prop_sum += ev_prop

    mean_prop = prop_sum / len(causal_events)
    mean_ips = total_weight / len(causal_events)
    empirical_weight = min(0.75, len(causal_events) / (len(causal_events) + 2.0))
    blended: dict[str, float] = {}
    for ch in SIGNAL_CHANNELS:
        emp_snips = weighted_sums[ch] / total_weight if total_weight > 0.0 else 0.0
        blended[ch] = empirical_weight * emp_snips + (1.0 - empirical_weight) * (prior_signals[ch] * base_ips)
    return blended, mean_prop, mean_ips


def compute_average_ranks(values_by_id: dict[str, float]) -> dict[str, float]:
    """Assign 1-based descending ranks with average-rank tie breaking."""
    if not values_by_id:
        return {}
    ordered = sorted(values_by_id.items(), key=lambda pair: (-pair[1], pair[0]))
    ranks: dict[str, float] = {}
    idx = 0
    total = len(ordered)
    while idx < total:
        end = idx + 1
        while end < total and math.isclose(ordered[end][1], ordered[idx][1], rel_tol=1e-12, abs_tol=1e-12):
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for pos in range(idx, end):
            ranks[ordered[pos][0]] = avg_rank
        idx = end
    return ranks


def fuse_heterogeneous_ranks(
    channel_values: dict[str, dict[str, float]],
    config: IpsDebiasConfig,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """TRAP-50: Scale-invariant heterogeneous rank fusion via RRF + normalized rank percentile.

    Avoids raw linear addition across mismatched engagement units (e.g. finish_rate in [0, 1]
    vs share_rate in [0, 0.02]). Positive monotone rescaling of any single channel leaves
    the fused score strictly invariant.
    """
    item_ids = sorted({item_id for per_ch in channel_values.values() for item_id in per_ch})
    if not item_ids:
        return {}, {}

    weight_sum = sum(max(0.0, float(config.signal_weights.get(ch, 0.0))) for ch in SIGNAL_CHANNELS)
    if weight_sum <= 0.0:
        raise FeedValidationError("Sum of signal_weights must be positive")
    norm_weights = {
        ch: max(0.0, float(config.signal_weights.get(ch, 0.0))) / weight_sum
        for ch in SIGNAL_CHANNELS
    }

    per_item_ranks: dict[str, dict[str, float]] = {item_id: {} for item_id in item_ids}
    fused: dict[str, float] = {item_id: 0.0 for item_id in item_ids}
    n_items = len(item_ids)
    rrf_k = max(1.0, float(config.rrf_k))
    max_rrf = 1.0 / (rrf_k + 1.0)
    min_rrf = 1.0 / (rrf_k + float(n_items))

    for ch in SIGNAL_CHANNELS:
        ranks = compute_average_ranks(channel_values.get(ch, {}))
        w_ch = norm_weights[ch]
        for item_id in item_ids:
            rk = ranks.get(item_id, float(n_items))
            per_item_ranks[item_id][ch] = rk
            rrf_raw = 1.0 / (rrf_k + rk)
            if n_items > 1 and max_rrf > min_rrf:
                rrf_norm = (rrf_raw - min_rrf) / (max_rrf - min_rrf)
                pct_score = (float(n_items) - rk) / float(n_items - 1)
            else:
                rrf_norm = 1.0
                pct_score = 1.0
            fused[item_id] += w_ch * (0.65 * rrf_norm + 0.35 * pct_score)

    return fused, per_item_ranks


def run_ips_debias_and_fusion(
    candidates: Sequence[RawCandidateSignal],
    request_ts: float,
    config: IpsDebiasConfig,
) -> IpsDebiasBatchResult:
    """Execute causal leakage filtering, SNIPS weighting, and heterogeneous rank fusion."""
    if not math.isfinite(request_ts):
        raise FeedValidationError("request_ts must be a finite timestamp")

    valid_candidates = [c for c in candidates if not c.is_padding]
    channel_values: dict[str, dict[str, float]] = {ch: {} for ch in SIGNAL_CHANNELS}
    meta_by_id: dict[str, tuple[float, float, int, int]] = {}
    total_causal = 0
    total_dropped = 0

    for cand in valid_candidates:
        causal_ev, dropped = filter_causal_events(cand.history_events, request_ts)
        total_causal += len(causal_ev)
        total_dropped += dropped
        blended, prop, ips_w = _aggregate_causal_signals(cand, causal_ev, config)
        for ch in SIGNAL_CHANNELS:
            channel_values[ch][cand.item_id] = blended[ch]
        meta_by_id[cand.item_id] = (prop, ips_w, len(causal_ev), dropped)

    sum_ips = sum(meta_by_id[c.item_id][1] for c in valid_candidates)
    sum_ips_sq = sum(meta_by_id[c.item_id][1] ** 2 for c in valid_candidates)
    ess = (sum_ips * sum_ips / sum_ips_sq) if sum_ips_sq > 0.0 else 0.0
    n_valid = len(valid_candidates)

    fused_scores, ranks_by_item = fuse_heterogeneous_ranks(channel_values, config)

    outputs: list[DebiasedCandidate] = []
    for cand in candidates:
        if cand.is_padding:
            outputs.append(
                DebiasedCandidate(
                    item_id=cand.item_id,
                    author_id=cand.author_id,
                    primary_category=cand.primary_category,
                    topic_id=cand.topic_id,
                    propensity=1.0,
                    ips_weight=0.0,
                    snips_weight=0.0,
                    channel_ranks={ch: 0.0 for ch in SIGNAL_CHANNELS},
                    debiased_score=0.0,
                    causal_events_used=0,
                    leaked_events_dropped=0,
                    ctr_logit=cand.ctr_logit,
                    watchtime_logit=cand.watchtime_logit,
                    duration_sec=cand.duration_sec,
                    tags=cand.tags,
                    is_cold_creator=cand.is_cold_creator,
                    creator_tier=cand.creator_tier,
                    relevance_label=cand.relevance_label,
                    is_padding=True,
                )
            )
            continue
        prop, ips_w, used_ev, dropped_ev = meta_by_id[cand.item_id]
        snips_w = (ips_w * n_valid / sum_ips) if sum_ips > 0.0 else 1.0
        outputs.append(
            DebiasedCandidate(
                item_id=cand.item_id,
                author_id=cand.author_id,
                primary_category=cand.primary_category,
                topic_id=cand.topic_id,
                propensity=prop,
                ips_weight=ips_w,
                snips_weight=snips_w,
                channel_ranks=ranks_by_item.get(cand.item_id, {ch: 1.0 for ch in SIGNAL_CHANNELS}),
                debiased_score=fused_scores.get(cand.item_id, 0.0),
                causal_events_used=used_ev,
                leaked_events_dropped=dropped_ev,
                ctr_logit=cand.ctr_logit,
                watchtime_logit=cand.watchtime_logit,
                duration_sec=cand.duration_sec,
                tags=cand.tags,
                is_cold_creator=cand.is_cold_creator,
                creator_tier=cand.creator_tier,
                relevance_label=cand.relevance_label,
                is_padding=False,
            )
        )

    return IpsDebiasBatchResult(
        request_ts=request_ts,
        candidates=tuple(outputs),
        total_causal_events=total_causal,
        total_leaked_events_dropped=total_dropped,
        effective_sample_size=ess,
    )
