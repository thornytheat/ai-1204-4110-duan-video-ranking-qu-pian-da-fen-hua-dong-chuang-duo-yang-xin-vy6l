"""Public data contracts for M4 rolling-window author and topic frequency capping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AuthorCapConfig:
    """Rolling-window cap and in-slate slot spacing thresholds."""

    lookback_sec: float = 3600.0
    max_author_impressions_in_window: int = 2
    max_topic_impressions_in_window: int = 3
    min_author_slot_gap: int = 3
    min_topic_slot_gap: int = 2
    soft_fatigue_penalty: float = 0.18

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> AuthorCapConfig:
        return cls(
            lookback_sec=float(raw.get("lookback_sec", 3600.0)),
            max_author_impressions_in_window=int(raw.get("max_author_impressions_in_window", 2)),
            max_topic_impressions_in_window=int(raw.get("max_topic_impressions_in_window", 3)),
            min_author_slot_gap=int(raw.get("min_author_slot_gap", 3)),
            min_topic_slot_gap=int(raw.get("min_topic_slot_gap", 2)),
            soft_fatigue_penalty=float(raw.get("soft_fatigue_penalty", 0.18)),
        )


@dataclass(frozen=True)
class ExposureRecord:
    """Single served impression written to or read from SQLite WAL."""

    user_id: str
    author_id: str
    topic_id: str
    item_id: str
    slot_index: int
    served_ts: float
    slate_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "author_id": self.author_id,
            "topic_id": self.topic_id,
            "item_id": self.item_id,
            "slot_index": self.slot_index,
            "served_ts": self.served_ts,
            "slate_id": self.slate_id,
        }


@dataclass(frozen=True)
class WindowExposureSnapshot:
    """Aggregated author and topic exposure counts inside [request_ts - lookback_sec, request_ts)."""

    user_id: str
    window_start_ts: float
    window_end_ts: float
    author_counts: dict[str, int]
    topic_counts: dict[str, int]
    total_impressions: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "window_start_ts": self.window_start_ts,
            "window_end_ts": self.window_end_ts,
            "author_counts": dict(self.author_counts),
            "topic_counts": dict(self.topic_counts),
            "total_impressions": self.total_impressions,
        }


@dataclass(frozen=True)
class CapDecision:
    """Historical rolling-window eligibility and fatigue penalty for a candidate."""

    item_id: str
    author_id: str
    topic_id: str
    allowed: bool
    fatigue_multiplier: float
    prior_author_hits: int
    prior_topic_hits: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "author_id": self.author_id,
            "topic_id": self.topic_id,
            "allowed": self.allowed,
            "fatigue_multiplier": round(self.fatigue_multiplier, 6),
            "prior_author_hits": self.prior_author_hits,
            "prior_topic_hits": self.prior_topic_hits,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SpacingViolation:
    """In-slate author or topic spacing conflict explanation."""

    allowed: bool
    violated_rule: str
    last_seen_slot: int | None
    required_gap: int
