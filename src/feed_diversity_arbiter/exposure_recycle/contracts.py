"""Public data contracts for M8 invalid-exposure recycle orders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ..core import FeedValidationError

SCOPE_FULL_SLATE = "full_slate"
SCOPE_TARGETED_ITEMS = "targeted_items"

STATUS_APPLIED = "applied"
STATUS_NO_EFFECTIVE = "no_effective_exposures"


@dataclass(frozen=True)
class ExposureRecycleRequest:
    """Risk-control recycle order targeting one historical slate.

    When ``item_ids`` is empty, the system adjudicates the recycle scope itself
    (``full_slate``): every still-effective impression of the slate is released.
    Otherwise only the explicitly targeted item exposures are touched.
    """

    recycle_id: str
    slate_id: str
    item_ids: tuple[str, ...] = ()
    note: str | None = None

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ExposureRecycleRequest:
        recycle_id = str(payload.get("recycle_id", "")).strip()
        slate_id = str(payload.get("slate_id", "")).strip()
        if not recycle_id:
            raise FeedValidationError("recycle_id must be a non-empty string")
        if not slate_id:
            raise FeedValidationError("slate_id must be a non-empty string")

        raw_items = payload.get("item_ids")
        if raw_items is None:
            item_ids: tuple[str, ...] = ()
        elif isinstance(raw_items, list):
            item_ids = tuple(str(v).strip() for v in raw_items if str(v).strip())
        else:
            raise FeedValidationError("item_ids must be a JSON list when provided")

        note_raw = payload.get("note")
        note = str(note_raw).strip() if note_raw is not None and str(note_raw).strip() else None
        return cls(recycle_id=recycle_id, slate_id=slate_id, item_ids=item_ids, note=note)

    @property
    def scope_mode(self) -> str:
        return SCOPE_TARGETED_ITEMS if self.item_ids else SCOPE_FULL_SLATE


@dataclass(frozen=True)
class RecycledExposureDetail:
    """One invalidated impression line in the verifiable recycle ledger."""

    impression_id: int
    slate_id: str
    user_id: str
    author_id: str
    topic_id: str
    item_id: str
    slot_index: int
    served_ts: float
    is_cold_creator: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "impression_id": self.impression_id,
            "slate_id": self.slate_id,
            "user_id": self.user_id,
            "author_id": self.author_id,
            "topic_id": self.topic_id,
            "item_id": self.item_id,
            "slot_index": self.slot_index,
            "served_ts": self.served_ts,
            "is_cold_creator": self.is_cold_creator,
        }


@dataclass(frozen=True)
class ExposureRecycleResult:
    """Deliverable, verifiable outcome of processing one recycle order."""

    recycle_id: str
    slate_id: str
    user_id: str
    scope_mode: str
    status: str
    idempotent_replay: bool
    requested_item_ids: tuple[str, ...]
    recycled_exposure_count: int
    cold_quota_released_count: int
    remaining_effective_exposure_count: int
    scope_rule: str
    scope_note: str
    recycled_exposures: tuple[RecycledExposureDetail, ...]
    unresolved_item_ids: tuple[str, ...] = field(default_factory=tuple)
    created_ts: float = 0.0
    applied_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "recycle_id": self.recycle_id,
            "slate_id": self.slate_id,
            "user_id": self.user_id,
            "scope_mode": self.scope_mode,
            "status": self.status,
            "idempotent_replay": self.idempotent_replay,
            "requested_item_ids": list(self.requested_item_ids),
            "recycled_exposure_count": self.recycled_exposure_count,
            "cold_quota_released_count": self.cold_quota_released_count,
            "remaining_effective_exposure_count": self.remaining_effective_exposure_count,
            "scope_rule": self.scope_rule,
            "scope_note": self.scope_note,
            "recycled_exposures": [row.to_dict() for row in self.recycled_exposures],
            "unresolved_item_ids": list(self.unresolved_item_ids),
            "created_ts": self.created_ts,
            "applied_ts": self.applied_ts,
        }
