"""Public data contracts for M1 IPS position-debiasing and rank fusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EngagementEvent:
    """Historical user interaction record attached to a candidate item."""

    item_id: str
    event_ts: float
    shown_position: int
    finish_rate: float
    like_rate: float
    share_rate: float
    comment_rate: float
    is_post_impression: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "event_ts": self.event_ts,
            "shown_position": self.shown_position,
            "finish_rate": self.finish_rate,
            "like_rate": self.like_rate,
            "share_rate": self.share_rate,
            "comment_rate": self.comment_rate,
            "is_post_impression": self.is_post_impression,
        }


@dataclass(frozen=True)
class RawCandidateSignal:
    """Candidate video entering IPS debiasing before multi-objective scoring."""

    item_id: str
    author_id: str
    primary_category: str
    topic_id: str
    logged_position: int
    finish_rate: float
    like_rate: float
    share_rate: float
    comment_rate: float
    ctr_logit: float = 0.0
    watchtime_logit: float = 0.0
    duration_sec: float = 30.0
    tags: tuple[str, ...] = ()
    is_cold_creator: bool = False
    creator_tier: str = "established"
    relevance_label: float = 0.0
    is_padding: bool = False
    history_events: tuple[EngagementEvent, ...] = ()


@dataclass(frozen=True)
class IpsDebiasConfig:
    """Parameters governing position propensity clipping and heterogeneous RRF."""

    position_decay_alpha: float = 0.42
    min_propensity: float = 0.15
    max_ips_weight: float = 5.0
    rrf_k: float = 12.0
    signal_weights: dict[str, float] = field(
        default_factory=lambda: {
            "finish_rate": 0.40,
            "like_rate": 0.25,
            "share_rate": 0.20,
            "comment_rate": 0.15,
        }
    )

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> IpsDebiasConfig:
        weights = dict(raw.get("signal_weights", {}))
        if not weights:
            weights = {
                "finish_rate": 0.40,
                "like_rate": 0.25,
                "share_rate": 0.20,
                "comment_rate": 0.15,
            }
        return cls(
            position_decay_alpha=float(raw.get("position_decay_alpha", 0.42)),
            min_propensity=float(raw.get("min_propensity", 0.15)),
            max_ips_weight=float(raw.get("max_ips_weight", 5.0)),
            rrf_k=float(raw.get("rrf_k", 12.0)),
            signal_weights={k: float(v) for k, v in weights.items()},
        )


@dataclass(frozen=True)
class DebiasedCandidate:
    """Candidate enriched with causal IPS weights and rank-fused engagement score."""

    item_id: str
    author_id: str
    primary_category: str
    topic_id: str
    propensity: float
    ips_weight: float
    snips_weight: float
    channel_ranks: dict[str, float]
    debiased_score: float
    causal_events_used: int
    leaked_events_dropped: int
    ctr_logit: float
    watchtime_logit: float
    duration_sec: float
    tags: tuple[str, ...] = ()
    is_cold_creator: bool = False
    creator_tier: str = "established"
    relevance_label: float = 0.0
    is_padding: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "author_id": self.author_id,
            "primary_category": self.primary_category,
            "topic_id": self.topic_id,
            "propensity": round(self.propensity, 6),
            "ips_weight": round(self.ips_weight, 6),
            "snips_weight": round(self.snips_weight, 6),
            "channel_ranks": {k: round(v, 4) for k, v in self.channel_ranks.items()},
            "debiased_score": round(self.debiased_score, 6),
            "causal_events_used": self.causal_events_used,
            "leaked_events_dropped": self.leaked_events_dropped,
            "is_cold_creator": self.is_cold_creator,
            "creator_tier": self.creator_tier,
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True)
class IpsDebiasBatchResult:
    """Output bundle from M1 IPS debiasing and heterogeneous rank fusion."""

    request_ts: float
    candidates: tuple[DebiasedCandidate, ...]
    total_causal_events: int
    total_leaked_events_dropped: int
    effective_sample_size: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_ts": self.request_ts,
            "candidate_count": len(self.candidates),
            "total_causal_events": self.total_causal_events,
            "total_leaked_events_dropped": self.total_leaked_events_dropped,
            "effective_sample_size": round(self.effective_sample_size, 6),
            "candidates": [item.to_dict() for item in self.candidates],
        }
