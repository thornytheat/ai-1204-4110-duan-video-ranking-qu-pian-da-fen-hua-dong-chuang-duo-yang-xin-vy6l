"""Public data contracts for M7 slate orchestration and SQLite WAL provenance recording."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class SlateRerankRequest:
    """End-to-end feed rerank request entering M7 arbiter orchestration."""

    user_id: str
    request_ts: float
    candidates: tuple[Mapping[str, Any], ...]
    user_segment: str = "general_active"
    slate_size: int | None = None
    slate_id: str | None = None
    persist_state: bool = True
    snapshot_path: str | None = None

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SlateRerankRequest:
        raw_cands = payload.get("candidates")
        if raw_cands is None:
            raw_cands = ()
        return cls(
            user_id=str(payload.get("user_id", "")).strip(),
            request_ts=float(payload.get("request_ts", 0.0)),
            candidates=tuple(raw_cands),
            user_segment=str(payload.get("user_segment", "general_active")).strip() or "general_active",
            slate_size=int(payload["slate_size"]) if payload.get("slate_size") is not None else None,
            slate_id=str(payload["slate_id"]).strip() if payload.get("slate_id") else None,
            persist_state=bool(payload.get("persist_state", True)),
            snapshot_path=str(payload["snapshot_path"]) if payload.get("snapshot_path") else None,
        )


@dataclass(frozen=True)
class SlateAuditReport:
    """Complete audit payload produced by one end-to-end feed reranking execution."""

    slate_id: str
    user_id: str
    user_segment: str
    request_ts: float
    slate_size_requested: int
    entries: tuple[dict[str, Any], ...]
    metrics: dict[str, Any]
    spacing_audit: dict[str, int]
    debias_summary: dict[str, Any]
    scorer_summary: dict[str, Any]
    viral_decay_evaluations: dict[str, dict[str, Any]]
    cap_suppressed_items: tuple[dict[str, Any], ...]
    cold_allocation: dict[str, Any]
    state_propagated: dict[str, int]
    snapshot_written: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slate_id": self.slate_id,
            "user_id": self.user_id,
            "user_segment": self.user_segment,
            "request_ts": self.request_ts,
            "slate_size_requested": self.slate_size_requested,
            "slot_count": len(self.entries),
            "entries": list(self.entries),
            "metrics": dict(self.metrics),
            "spacing_audit": dict(self.spacing_audit),
            "debias_summary": dict(self.debias_summary),
            "scorer_summary": dict(self.scorer_summary),
            "viral_decay_evaluations": dict(self.viral_decay_evaluations),
            "cap_suppressed_items": list(self.cap_suppressed_items),
            "cold_allocation": dict(self.cold_allocation),
            "state_propagated": dict(self.state_propagated),
            "snapshot_written": self.snapshot_written,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class PersistedSlateSummary:
    """Compact summary row read from SQLite WAL feed_slates history."""

    slate_id: str
    user_id: str
    user_segment: str
    request_ts: float
    slot_count: int
    gini_category: float
    ilad_score: float
    ndcg_at_k: float
    metric_status: str
    cold_slots_granted: int
    created_ts: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "slate_id": self.slate_id,
            "user_id": self.user_id,
            "user_segment": self.user_segment,
            "request_ts": self.request_ts,
            "slot_count": self.slot_count,
            "gini_category": round(self.gini_category, 6),
            "ilad_score": round(self.ilad_score, 6),
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "metric_status": self.metric_status,
            "cold_slots_granted": self.cold_slots_granted,
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class SlateDetailRecord:
    """Full persisted slate record including normalized slate_items rows."""

    summary: PersistedSlateSummary
    items: tuple[dict[str, Any], ...]
    audit_payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary.to_dict(),
            "items": list(self.items),
            "audit_payload": dict(self.audit_payload),
        }
