"""Numerically stable log-sum-exp scorer (TRAP-31) with padding invariance (TRAP-53)."""

from __future__ import annotations

import math
from typing import Sequence

from ..core import FeedValidationError
from .contracts import BatchScoreReport, MultiObjectiveInput, ScoredCandidate, ScorerConfig


def stable_sigmoid(logit: float) -> float:
    """TRAP-31: Overflow-free logistic sigmoid across extreme logits (±500 and beyond)."""
    if not math.isfinite(logit):
        raise FeedValidationError(f"Non-finite logit encountered: {logit}")
    if logit >= 0.0:
        exp_neg = math.exp(-logit)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(logit)
    return exp_pos / (1.0 + exp_pos)


def stable_softplus(logit: float) -> float:
    """TRAP-31: Overflow-free softplus log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|))."""
    if not math.isfinite(logit):
        raise FeedValidationError(f"Non-finite logit encountered: {logit}")
    if logit >= 0.0:
        return logit + math.log1p(math.exp(-logit))
    return math.log1p(math.exp(logit))


def stable_log_sum_exp(values: Sequence[float]) -> float:
    """TRAP-31: Shift-invariant log-sum-exp avoiding exp() overflow and underflow."""
    if not values:
        return float("-inf")
    for val in values:
        if not math.isfinite(val):
            raise FeedValidationError(f"Non-finite value in log_sum_exp: {val}")
    anchor = max(values)
    acc = sum(math.exp(val - anchor) for val in values)
    return anchor + math.log(acc)


def masked_stable_softmax(
    logits: Sequence[float],
    valid_mask: Sequence[bool],
    temperature: float = 1.0,
) -> tuple[list[float], float]:
    """TRAP-31 & TRAP-53: Compute masked softmax strictly ignoring padded positions."""
    if len(logits) != len(valid_mask):
        raise FeedValidationError("logits and valid_mask lengths must match")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise FeedValidationError("temperature must be finite and positive")

    active_indices = [idx for idx, is_valid in enumerate(valid_mask) if is_valid]
    if not active_indices:
        return [0.0 for _ in logits], 0.0

    scaled_active = [logits[idx] / temperature for idx in active_indices]
    lse = stable_log_sum_exp(scaled_active)
    probs = [0.0 for _ in logits]
    for idx, scaled in zip(active_indices, scaled_active):
        probs[idx] = math.exp(scaled - lse)
    return probs, lse


def score_single_item(item: MultiObjectiveInput, config: ScorerConfig) -> tuple[float, float, float, float, float]:
    """Compute per-item stabilized CTR prob, expected watchtime, and multi-objective score.

    Purely element-wise so padding entries in a batch can never alter a valid item's score.
    """
    if config.temperature <= 0.0 or not math.isfinite(config.temperature):
        raise FeedValidationError("Scorer temperature must be positive and finite")
    weight_total = config.ctr_weight + config.watchtime_weight + config.debias_weight
    if weight_total <= 0.0:
        raise FeedValidationError("Sum of multi-objective weights must be positive")

    w_ctr = config.ctr_weight / weight_total
    w_wt = config.watchtime_weight / weight_total
    w_deb = config.debias_weight / weight_total

    scaled_ctr = item.ctr_logit / config.temperature
    scaled_wt = item.watchtime_logit / config.temperature
    ctr_prob = stable_sigmoid(scaled_ctr)

    watch_ratio = stable_sigmoid(scaled_wt)
    duration_cap = min(max(1.0, float(item.duration_sec)), max(1.0, float(config.max_watchtime_sec)))
    expected_watch_sec = watch_ratio * duration_cap
    watch_norm = math.log1p(expected_watch_sec) / math.log1p(max(1.0, float(config.max_watchtime_sec)))

    # Log-sum-exp smooth-max blend of calibrated log-probabilities (TRAP-31)
    log_ctr = -stable_softplus(-scaled_ctr)
    log_wt = -stable_softplus(-scaled_wt)
    deb_clamped = max(1e-6, min(1.0, float(item.debiased_score)))
    log_deb = math.log(deb_clamped)

    log_terms: list[float] = []
    if w_ctr > 0.0:
        log_terms.append(math.log(w_ctr) + log_ctr)
    if w_wt > 0.0:
        log_terms.append(math.log(w_wt) + log_wt)
    if w_deb > 0.0:
        log_terms.append(math.log(w_deb) + log_deb)
    log_odds_fusion = stable_log_sum_exp(log_terms)
    lse_prob = math.exp(min(0.0, log_odds_fusion))

    linear_blend = w_ctr * ctr_prob + w_wt * watch_norm + w_deb * max(0.0, min(1.0, float(item.debiased_score)))
    multi_obj_score = 0.55 * linear_blend + 0.45 * lse_prob
    return ctr_prob, expected_watch_sec, watch_norm, log_odds_fusion, multi_obj_score


def score_candidate_batch(
    items: Sequence[MultiObjectiveInput],
    config: ScorerConfig,
) -> BatchScoreReport:
    """TRAP-53: Score a batch with strict padding isolation and batch-vs-single invariance."""
    valid_mask = [not item.is_padding for item in items]
    per_item_metrics: list[tuple[float, float, float, float, float] | None] = []
    fusion_logits: list[float] = []
    max_abs_logit = 0.0

    for item in items:
        if item.is_padding:
            per_item_metrics.append(None)
            fusion_logits.append(0.0)
            continue
        max_abs_logit = max(max_abs_logit, abs(item.ctr_logit), abs(item.watchtime_logit))
        metrics = score_single_item(item, config)
        per_item_metrics.append(metrics)
        fusion_logits.append(metrics[3])

    softmax_shares, log_z = masked_stable_softmax(fusion_logits, valid_mask, temperature=1.0)

    scored: list[ScoredCandidate] = []
    valid_count = 0
    padding_count = 0
    for idx, item in enumerate(items):
        if item.is_padding:
            padding_count += 1
            scored.append(
                ScoredCandidate(
                    item_id=item.item_id,
                    author_id=item.author_id,
                    primary_category=item.primary_category,
                    topic_id=item.topic_id,
                    ctr_prob=0.0,
                    expected_watchtime_sec=0.0,
                    watchtime_norm=0.0,
                    debiased_score=0.0,
                    log_odds_fusion=0.0,
                    multi_obj_score=0.0,
                    batch_softmax_share=0.0,
                    duration_sec=item.duration_sec,
                    tags=item.tags,
                    is_cold_creator=item.is_cold_creator,
                    creator_tier=item.creator_tier,
                    relevance_label=item.relevance_label,
                    is_padding=True,
                )
            )
            continue

        valid_count += 1
        ctr_prob, exp_wt, wt_norm, log_fusion, composite = per_item_metrics[idx]  # type: ignore[misc]
        scored.append(
            ScoredCandidate(
                item_id=item.item_id,
                author_id=item.author_id,
                primary_category=item.primary_category,
                topic_id=item.topic_id,
                ctr_prob=ctr_prob,
                expected_watchtime_sec=exp_wt,
                watchtime_norm=wt_norm,
                debiased_score=item.debiased_score,
                log_odds_fusion=log_fusion,
                multi_obj_score=composite,
                batch_softmax_share=softmax_shares[idx],
                duration_sec=item.duration_sec,
                tags=item.tags,
                is_cold_creator=item.is_cold_creator,
                creator_tier=item.creator_tier,
                relevance_label=item.relevance_label,
                is_padding=False,
            )
        )

    return BatchScoreReport(
        items=tuple(scored),
        valid_count=valid_count,
        padding_count=padding_count,
        log_partition_value=log_z,
        max_abs_logit_seen=max_abs_logit,
    )
