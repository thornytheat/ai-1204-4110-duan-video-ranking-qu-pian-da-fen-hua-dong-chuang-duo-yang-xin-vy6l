"""Cross-module slate orchestration propagating state across M1..M6 via public facades."""

from __future__ import annotations

import hashlib
import math
from typing import Any

from ..author_window_cap.contracts import ExposureRecord
from ..author_window_cap.service import AuthorWindowCapService
from ..category_mmr_rerank.contracts import MmrCandidate, RankedSlateEntry
from ..category_mmr_rerank.service import CategoryMmrRerankService
from ..cold_creator_boost.contracts import ColdCreatorCandidate
from ..cold_creator_boost.service import ColdCreatorBoostService
from ..core import FeedValidationError
from ..ctr_watchtime_scorer.service import CtrWatchtimeScorerService
from ..ips_bias_corrector.service import IpsBiasCorrectorService
from ..viral_decay_clock.service import ViralDecayClockService
from .contracts import SlateAuditReport, SlateRerankRequest


def _generate_slate_id(user_id: str, request_ts: float, item_ids: list[str]) -> str:
    seed = f"{user_id}|{request_ts:.6f}|{'|'.join(item_ids)}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"slate_{user_id}_{int(request_ts)}_{digest}"


def _inject_cold_creators(
    base_entries: list[RankedSlateEntry],
    cold_items: list[ColdCreatorCandidate],
    target_positions: tuple[int, ...],
    slate_size: int,
) -> tuple[list[RankedSlateEntry], list[ColdCreatorCandidate]]:
    """Interleave guaranteed cold-creator candidates into conserved target slots."""
    if not cold_items or slate_size <= 0:
        return base_entries[:slate_size], []

    existing_ids = {entry.item_id for entry in base_entries}
    to_insert = [cand for cand in cold_items if cand.item_id not in existing_ids]
    if not to_insert:
        present_cold = [c for c in cold_items if c.item_id in existing_ids]
        return base_entries[:slate_size], present_cold

    working = list(base_entries)
    actually_granted: list[ColdCreatorCandidate] = [c for c in cold_items if c.item_id in existing_ids]
    pos_iter = list(target_positions)

    for idx, cold_cand in enumerate(to_insert):
        insert_pos = pos_iter[idx] if idx < len(pos_iter) else len(working)
        insert_pos = max(0, min(insert_pos, len(working)))
        cold_entry = RankedSlateEntry(
            rank_pos=insert_pos,
            item_id=cold_cand.item_id,
            author_id=cold_cand.author_id,
            primary_category=cold_cand.primary_category,
            topic_id=cold_cand.topic_id,
            debiased_score=cold_cand.debiased_score,
            multi_obj_score=cold_cand.multi_obj_score,
            decay_multiplier=cold_cand.decay_multiplier,
            fatigue_multiplier=cold_cand.fatigue_multiplier,
            mmr_score=cold_cand.effective_score,
            redundancy_penalty=0.0,
            effective_score=cold_cand.effective_score,
            tags=cold_cand.tags,
            is_cold_creator=True,
            creator_tier=cold_cand.creator_tier,
            relevance_label=cold_cand.relevance_label,
            relaxed_constraint=False,
        )
        working.insert(insert_pos, cold_entry)
        actually_granted.append(cold_cand)

    # Trim to slate_size while protecting guaranteed cold-creator entries from eviction
    if len(working) > slate_size:
        protected_ids = {c.item_id for c in actually_granted}
        trimmed: list[RankedSlateEntry] = []
        overflow = len(working) - slate_size
        drop_indices: set[int] = set()
        for rev_idx in range(len(working) - 1, -1, -1):
            if overflow <= 0:
                break
            if working[rev_idx].item_id not in protected_ids:
                drop_indices.add(rev_idx)
                overflow -= 1
        for i, entry in enumerate(working):
            if i not in drop_indices:
                trimmed.append(entry)
        working = trimmed[:slate_size]

    reindexed = [
        RankedSlateEntry(
            rank_pos=pos,
            item_id=e.item_id,
            author_id=e.author_id,
            primary_category=e.primary_category,
            topic_id=e.topic_id,
            debiased_score=e.debiased_score,
            multi_obj_score=e.multi_obj_score,
            decay_multiplier=e.decay_multiplier,
            fatigue_multiplier=e.fatigue_multiplier,
            mmr_score=e.mmr_score,
            redundancy_penalty=e.redundancy_penalty,
            effective_score=e.effective_score,
            tags=e.tags,
            is_cold_creator=e.is_cold_creator,
            creator_tier=e.creator_tier,
            relevance_label=e.relevance_label,
            relaxed_constraint=e.relaxed_constraint,
        )
        for pos, e in enumerate(working)
    ]
    final_ids = {e.item_id for e in reindexed}
    granted_in_slate = [c for c in actually_granted if c.item_id in final_ids]
    return reindexed, granted_in_slate


def execute_rerank_pipeline(
    request: SlateRerankRequest,
    *,
    default_slate_size: int,
    ips_service: IpsBiasCorrectorService,
    scorer_service: CtrWatchtimeScorerService,
    decay_service: ViralDecayClockService,
    author_cap_service: AuthorWindowCapService,
    mmr_service: CategoryMmrRerankService,
    cold_boost_service: ColdCreatorBoostService,
) -> tuple[SlateAuditReport, list[RankedSlateEntry], list[ColdCreatorCandidate]]:
    """Run M1 -> M2 -> M3 -> M4 -> M5 -> M6 pipeline and prepare state propagation."""
    if not request.user_id:
        raise FeedValidationError("user_id must be non-empty")
    if not math.isfinite(request.request_ts):
        raise FeedValidationError("request_ts must be a finite timestamp")

    slate_size = request.slate_size if request.slate_size is not None else default_slate_size
    if slate_size < 0:
        raise FeedValidationError("slate_size must be non-negative")

    warnings: list[str] = []

    # M1: Causal IPS debiasing & heterogeneous rank fusion (TRAP-42, TRAP-50)
    debias_res = ips_service.debias_from_dicts(request.candidates, request_ts=request.request_ts)
    if debias_res.total_leaked_events_dropped > 0:
        warnings.append(
            f"dropped_{debias_res.total_leaked_events_dropped}_post_request_leakage_events"
        )

    # M2: Numerically stable multi-objective CTR + watchtime scorer (TRAP-31, TRAP-53)
    score_report = scorer_service.score_debiased_candidates(debias_res.candidates)
    valid_scored = score_report.valid_items()

    # M3: Persisted SQLite WAL viral topic half-life decay clock (TRAP-23)
    topic_ids = [item.topic_id for item in valid_scored]
    decay_evals = decay_service.evaluate_many(topic_ids, query_ts=request.request_ts)

    # M4: Persisted SQLite WAL rolling-window author/topic cap & fatigue evaluation
    window_snapshot = author_cap_service.load_window_snapshot(
        request.user_id,
        request_ts=request.request_ts,
    )

    mmr_pool: list[MmrCandidate] = []
    suppressed_entries: list[dict[str, Any]] = []
    cold_pool: list[ColdCreatorCandidate] = []

    for item in valid_scored:
        decay_ev = decay_evals[item.topic_id]
        cap_dec = author_cap_service.evaluate_candidate(
            item_id=item.item_id,
            author_id=item.author_id,
            topic_id=item.topic_id,
            snapshot=window_snapshot,
        )
        if not cap_dec.allowed:
            suppressed_entries.append(cap_dec.to_dict())
            continue

        eff_score = item.multi_obj_score * decay_ev.decay_multiplier * cap_dec.fatigue_multiplier
        mmr_cand = MmrCandidate(
            item_id=item.item_id,
            author_id=item.author_id,
            primary_category=item.primary_category,
            topic_id=item.topic_id,
            debiased_score=item.debiased_score,
            multi_obj_score=item.multi_obj_score,
            decay_multiplier=decay_ev.decay_multiplier,
            fatigue_multiplier=cap_dec.fatigue_multiplier,
            effective_score=eff_score,
            tags=item.tags,
            is_cold_creator=item.is_cold_creator,
            creator_tier=item.creator_tier,
            relevance_label=item.relevance_label,
            prior_author_hits=cap_dec.prior_author_hits,
        )
        mmr_pool.append(mmr_cand)
        if item.is_cold_creator:
            cold_pool.append(
                ColdCreatorCandidate(
                    item_id=item.item_id,
                    author_id=item.author_id,
                    primary_category=item.primary_category,
                    topic_id=item.topic_id,
                    creator_tier=item.creator_tier,
                    effective_score=eff_score,
                    debiased_score=item.debiased_score,
                    multi_obj_score=item.multi_obj_score,
                    decay_multiplier=decay_ev.decay_multiplier,
                    fatigue_multiplier=cap_dec.fatigue_multiplier,
                    tags=item.tags,
                    relevance_label=item.relevance_label,
                )
            )

    if valid_scored and not mmr_pool:
        warnings.append("all_candidates_suppressed_by_rolling_window_cap")

    # M5: Sliding-window category MMR reranking (TRAP-43 safe metrics)
    mmr_result = mmr_service.rerank(mmr_pool, slate_size=slate_size)
    if mmr_result.relaxed_slots > 0:
        warnings.append(f"mmr_relaxed_{mmr_result.relaxed_slots}_slots_due_to_pool_skew")

    # M6: Cold-start creator slot conservation & guaranteed slot injection (TRAP-24)
    already_selected_ids = {e.item_id for e in mmr_result.entries if e.is_cold_creator}
    cold_plan = cold_boost_service.plan_allocation(
        cold_pool,
        slate_size=slate_size,
        user_segment=request.user_segment,
        already_selected_item_ids=already_selected_ids,
        author_cap_config=author_cap_service.config,
    )

    final_entries, granted_cold = _inject_cold_creators(
        list(mmr_result.entries),
        list(cold_plan.selected_items),
        cold_plan.target_positions,
        slate_size,
    )

    # Recompute final TRAP-43 safe metrics and M4 spacing compliance on the finalized slate
    final_metrics = mmr_service.evaluate_metrics(final_entries, mmr_pool)
    spacing_audit = author_cap_service.audit_slate_spacing(
        [e.author_id for e in final_entries],
        [e.topic_id for e in final_entries],
    )

    # Resolve slate_id before state propagation so M4 impression rows carry their provenance key.
    slate_id = request.slate_id or _generate_slate_id(
        request.user_id,
        request.request_ts,
        [e.item_id for e in final_entries],
    )

    # Propagate state back to M4 and M6 in SQLite WAL when persist_state=True
    impressions_written = 0
    cold_grants_written = 0
    if request.persist_state and final_entries:
        impressions = [
            ExposureRecord(
                user_id=request.user_id,
                author_id=entry.author_id,
                topic_id=entry.topic_id,
                item_id=entry.item_id,
                slot_index=entry.rank_pos,
                served_ts=request.request_ts,
                slate_id=slate_id,
            )
            for entry in final_entries
        ]
        impressions_written = author_cap_service.record_impressions(impressions)
        cold_entries_as_cands = [
            ColdCreatorCandidate(
                item_id=e.item_id,
                author_id=e.author_id,
                primary_category=e.primary_category,
                topic_id=e.topic_id,
                creator_tier=e.creator_tier,
                effective_score=e.effective_score,
                debiased_score=e.debiased_score,
                multi_obj_score=e.multi_obj_score,
                decay_multiplier=e.decay_multiplier,
                fatigue_multiplier=e.fatigue_multiplier,
                tags=e.tags,
                relevance_label=e.relevance_label,
            )
            for e in final_entries
            if e.is_cold_creator
        ]
        cold_grants_written = cold_boost_service.commit_grants(
            cold_entries_as_cands,
            user_segment=request.user_segment,
            grant_ts=request.request_ts,
        )

    report = SlateAuditReport(
        slate_id=slate_id,
        user_id=request.user_id,
        user_segment=request.user_segment,
        request_ts=request.request_ts,
        slate_size_requested=slate_size,
        entries=tuple(entry.to_dict() for entry in final_entries),
        metrics=final_metrics.to_dict(),
        spacing_audit=spacing_audit,
        debias_summary={
            "total_causal_events": debias_res.total_causal_events,
            "total_leaked_events_dropped": debias_res.total_leaked_events_dropped,
            "effective_sample_size": round(debias_res.effective_sample_size, 6),
        },
        scorer_summary={
            "valid_count": score_report.valid_count,
            "padding_count": score_report.padding_count,
            "log_partition_value": round(score_report.log_partition_value, 6),
            "max_abs_logit_seen": round(score_report.max_abs_logit_seen, 4),
        },
        viral_decay_evaluations={tid: ev.to_dict() for tid, ev in decay_evals.items()},
        cap_suppressed_items=tuple(suppressed_entries),
        cold_allocation=cold_plan.to_dict(),
        state_propagated={
            "author_impressions_recorded": impressions_written,
            "cold_creator_grants_recorded": cold_grants_written,
            "viral_topics_evaluated": len(decay_evals),
        },
        warnings=tuple(warnings),
    )
    return report, final_entries, granted_cold
