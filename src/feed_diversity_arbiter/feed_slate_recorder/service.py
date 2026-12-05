"""SQLite WAL service facade for M7 slate orchestration and provenance history."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..author_window_cap.service import AuthorWindowCapService
from ..category_mmr_rerank.contracts import RankedSlateEntry
from ..category_mmr_rerank.service import CategoryMmrRerankService
from ..cold_creator_boost.service import ColdCreatorBoostService
from ..core import SlateDatabase, load_rerank_config, write_atomic_json
from ..ctr_watchtime_scorer.service import CtrWatchtimeScorerService
from ..exposure_recycle.contracts import ExposureRecycleRequest, ExposureRecycleResult
from ..exposure_recycle.service import ExposureRecycleService
from ..ips_bias_corrector.service import IpsBiasCorrectorService
from ..viral_decay_clock.contracts import TopicUpdateSummary
from ..viral_decay_clock.service import ViralDecayClockService
from .contracts import (
    PersistedSlateSummary,
    SlateAuditReport,
    SlateDetailRecord,
    SlateRerankRequest,
)
from .slate_orchestrator import execute_rerank_pipeline


class FeedSlateRecorderService:
    """Coordinates M1..M6 reranking, cross-module SQLite WAL updates, and slate provenance."""

    def __init__(
        self,
        db: SlateDatabase,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.db = db
        self.config = dict(config) if config is not None else load_rerank_config()
        self.default_slate_size = int(self.config.get("slate_size", 10))
        self.ips_service = IpsBiasCorrectorService.from_config_dict(self.config)
        self.scorer_service = CtrWatchtimeScorerService.from_config_dict(self.config)
        self.decay_service = ViralDecayClockService.from_config_dict(self.db, self.config)
        self.author_cap_service = AuthorWindowCapService.from_config_dict(self.db, self.config)
        self.mmr_service = CategoryMmrRerankService.from_config_dict(
            self.config,
            author_cap_service=self.author_cap_service,
        )
        self.cold_boost_service = ColdCreatorBoostService.from_config_dict(self.db, self.config)
        self.recycle_service = ExposureRecycleService(self.db)

    @classmethod
    def from_paths(
        cls,
        db_path: str | Path,
        config_path: str | Path | None = None,
    ) -> FeedSlateRecorderService:
        db = SlateDatabase(db_path)
        cfg = load_rerank_config(config_path)
        return cls(db=db, config=cfg)

    def update_viral_topics(
        self,
        topics: Sequence[Mapping[str, Any]],
        *,
        updated_ts: float | None = None,
    ) -> TopicUpdateSummary:
        """Persist hot-topic lifecycle definitions in M3 SQLite WAL store."""
        specs = self.decay_service.parse_topic_specs(
            topics,
            default_updated_ts=updated_ts if updated_ts is not None else time.time(),
        )
        return self.decay_service.upsert_topics(specs, updated_ts=updated_ts)

    def rerank_and_record(self, request: SlateRerankRequest) -> SlateAuditReport:
        """Run full M1..M6 pipeline, propagate WAL state, and persist slate provenance."""
        report, final_entries, _ = execute_rerank_pipeline(
            request,
            default_slate_size=self.default_slate_size,
            ips_service=self.ips_service,
            scorer_service=self.scorer_service,
            decay_service=self.decay_service,
            author_cap_service=self.author_cap_service,
            mmr_service=self.mmr_service,
            cold_boost_service=self.cold_boost_service,
        )

        snapshot_str: str | None = None
        if request.snapshot_path:
            written = write_atomic_json(request.snapshot_path, report.to_dict())
            snapshot_str = str(written)
            report = SlateAuditReport(
                slate_id=report.slate_id,
                user_id=report.user_id,
                user_segment=report.user_segment,
                request_ts=report.request_ts,
                slate_size_requested=report.slate_size_requested,
                entries=report.entries,
                metrics=report.metrics,
                spacing_audit=report.spacing_audit,
                debias_summary=report.debias_summary,
                scorer_summary=report.scorer_summary,
                viral_decay_evaluations=report.viral_decay_evaluations,
                cap_suppressed_items=report.cap_suppressed_items,
                cold_allocation=report.cold_allocation,
                state_propagated=report.state_propagated,
                snapshot_written=snapshot_str,
                warnings=report.warnings,
            )

        if request.persist_state:
            self._persist_slate_record(report, final_entries)

        return report

    def _persist_slate_record(
        self,
        report: SlateAuditReport,
        entries: Sequence[RankedSlateEntry],
    ) -> None:
        now_ts = time.time()
        cold_slots_granted = sum(1 for e in entries if e.is_cold_creator)
        payload_json = json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO feed_slates (
                    slate_id, user_id, user_segment, request_ts, slot_count,
                    gini_category, ilad_score, ndcg_at_k, metric_status,
                    cold_slots_granted, payload_json, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.slate_id,
                    report.user_id,
                    report.user_segment,
                    report.request_ts,
                    len(entries),
                    float(report.metrics.get("gini_category", 0.0)),
                    float(report.metrics.get("ilad_score", 0.0)),
                    float(report.metrics.get("ndcg_at_k", 0.0)),
                    str(report.metrics.get("metric_status", "ok")),
                    cold_slots_granted,
                    payload_json,
                    now_ts,
                ),
            )
            if entries:
                conn.executemany(
                    """
                    INSERT INTO slate_items (
                        slate_id, rank_pos, item_id, author_id, primary_category,
                        topic_id, debiased_score, multi_obj_score, decay_multiplier,
                        final_score, is_cold_creator
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            report.slate_id,
                            entry.rank_pos,
                            entry.item_id,
                            entry.author_id,
                            entry.primary_category,
                            entry.topic_id,
                            entry.debiased_score,
                            entry.multi_obj_score,
                            entry.decay_multiplier,
                            entry.effective_score,
                            1 if entry.is_cold_creator else 0,
                        )
                        for entry in entries
                    ],
                )

    def list_slates(
        self,
        *,
        user_id: str | None = None,
        limit: int = 20,
    ) -> list[PersistedSlateSummary]:
        safe_limit = max(1, min(200, int(limit)))
        with self.db.connect() as conn:
            if user_id:
                rows = conn.execute(
                    """
                    SELECT slate_id, user_id, user_segment, request_ts, slot_count,
                           gini_category, ilad_score, ndcg_at_k, metric_status,
                           cold_slots_granted, created_ts
                    FROM feed_slates
                    WHERE user_id = ?
                    ORDER BY request_ts DESC, created_ts DESC
                    LIMIT ?
                    """,
                    (user_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT slate_id, user_id, user_segment, request_ts, slot_count,
                           gini_category, ilad_score, ndcg_at_k, metric_status,
                           cold_slots_granted, created_ts
                    FROM feed_slates
                    ORDER BY request_ts DESC, created_ts DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
        return [
            PersistedSlateSummary(
                slate_id=str(row["slate_id"]),
                user_id=str(row["user_id"]),
                user_segment=str(row["user_segment"]),
                request_ts=float(row["request_ts"]),
                slot_count=int(row["slot_count"]),
                gini_category=float(row["gini_category"]),
                ilad_score=float(row["ilad_score"]),
                ndcg_at_k=float(row["ndcg_at_k"]),
                metric_status=str(row["metric_status"]),
                cold_slots_granted=int(row["cold_slots_granted"]),
                created_ts=float(row["created_ts"]),
            )
            for row in rows
        ]

    def get_slate(self, slate_id: str) -> SlateDetailRecord | None:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT slate_id, user_id, user_segment, request_ts, slot_count,
                       gini_category, ilad_score, ndcg_at_k, metric_status,
                       cold_slots_granted, payload_json, created_ts
                FROM feed_slates
                WHERE slate_id = ?
                """,
                (slate_id,),
            ).fetchone()
            if row is None:
                return None
            item_rows = conn.execute(
                """
                SELECT rank_pos, item_id, author_id, primary_category, topic_id,
                       debiased_score, multi_obj_score, decay_multiplier,
                       final_score, is_cold_creator
                FROM slate_items
                WHERE slate_id = ?
                ORDER BY rank_pos ASC
                """,
                (slate_id,),
            ).fetchall()

        summary = PersistedSlateSummary(
            slate_id=str(row["slate_id"]),
            user_id=str(row["user_id"]),
            user_segment=str(row["user_segment"]),
            request_ts=float(row["request_ts"]),
            slot_count=int(row["slot_count"]),
            gini_category=float(row["gini_category"]),
            ilad_score=float(row["ilad_score"]),
            ndcg_at_k=float(row["ndcg_at_k"]),
            metric_status=str(row["metric_status"]),
            cold_slots_granted=int(row["cold_slots_granted"]),
            created_ts=float(row["created_ts"]),
        )
        items = tuple(
            {
                "rank_pos": int(ir["rank_pos"]),
                "item_id": str(ir["item_id"]),
                "author_id": str(ir["author_id"]),
                "primary_category": str(ir["primary_category"]),
                "topic_id": str(ir["topic_id"]),
                "debiased_score": float(ir["debiased_score"]),
                "multi_obj_score": float(ir["multi_obj_score"]),
                "decay_multiplier": float(ir["decay_multiplier"]),
                "final_score": float(ir["final_score"]),
                "is_cold_creator": bool(ir["is_cold_creator"]),
            }
            for ir in item_rows
        )
        audit_payload = json.loads(str(row["payload_json"]))
        return SlateDetailRecord(summary=summary, items=items, audit_payload=audit_payload)

    def recycle_exposures(self, request: ExposureRecycleRequest) -> ExposureRecycleResult:
        """M8: invalidate ineffective exposures of a historical slate (idempotent per order)."""
        return self.recycle_service.recycle(request)

    def get_recycle_order(self, recycle_id: str) -> ExposureRecycleResult | None:
        """Fetch a verifiable recycle order result, or None when the order is unknown."""
        from ..core import RecycleOrderNotFoundError

        try:
            return self.recycle_service.get_recycle_order(recycle_id)
        except RecycleOrderNotFoundError:
            return None

    def list_recycle_orders(
        self,
        *,
        slate_id: str | None = None,
        limit: int = 20,
    ) -> list[ExposureRecycleResult]:
        return self.recycle_service.list_recycle_orders(slate_id=slate_id, limit=limit)
