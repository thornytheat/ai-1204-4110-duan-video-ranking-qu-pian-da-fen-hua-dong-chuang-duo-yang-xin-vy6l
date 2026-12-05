"""Public data contracts for M2 stabilized multi-objective CTR and watchtime scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScorerConfig:
    """Multi-objective weights and temperature for CTR + watchtime fusion."""

    ctr_weight: float = 0.45
    watchtime_weight: float = 0.35
    debias_weight: float = 0.20
    temperature: float = 1.0
    max_watchtime_sec: float = 180.0

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> ScorerConfig:
        return cls(
            ctr_weight=float(raw.get("ctr_weight", 0.45)),
            watchtime_weight=float(raw.get("watchtime_weight", 0.35)),
            debias_weight=float(raw.get("debias_weight", 0.20)),
            temperature=float(raw.get("temperature", 1.0)),
            max_watchtime_sec=float(raw.get("max_watchtime_sec", 180.0)),
        )


@dataclass(frozen=True)
class MultiObjectiveInput:
    """Single item logit inputs entering stabilized multi-objective scoring."""

    item_id: str
    author_id: str
    primary_category: str
    topic_id: str
    ctr_logit: float
    watchtime_logit: float
    debiased_score: float
    duration_sec: float = 30.0
    tags: tuple[str, ...] = ()
    is_cold_creator: bool = False
    creator_tier: str = "established"
    relevance_label: float = 0.0
    is_padding: bool = False


@dataclass(frozen=True)
class ScoredCandidate:
    """Numerically stabilized CTR, watchtime, and composite multi-objective score."""

    item_id: str
    author_id: str
    primary_category: str
    topic_id: str
    ctr_prob: float
    expected_watchtime_sec: float
    watchtime_norm: float
    debiased_score: float
    log_odds_fusion: float
    multi_obj_score: float
    batch_softmax_share: float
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
            "ctr_prob": round(self.ctr_prob, 8),
            "expected_watchtime_sec": round(self.expected_watchtime_sec, 4),
            "watchtime_norm": round(self.watchtime_norm, 8),
            "debiased_score": round(self.debiased_score, 6),
            "log_odds_fusion": round(self.log_odds_fusion, 6),
            "multi_obj_score": round(self.multi_obj_score, 8),
            "batch_softmax_share": round(self.batch_softmax_share, 8),
            "is_cold_creator": self.is_cold_creator,
            "creator_tier": self.creator_tier,
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True)
class BatchScoreReport:
    """Scoring output preserving exact single-vs-padded-batch invariance."""

    items: tuple[ScoredCandidate, ...]
    valid_count: int
    padding_count: int
    log_partition_value: float
    max_abs_logit_seen: float

    def valid_items(self) -> list[ScoredCandidate]:
        return [item for item in self.items if not item.is_padding]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_count": self.valid_count,
            "padding_count": self.padding_count,
            "log_partition_value": round(self.log_partition_value, 6),
            "max_abs_logit_seen": round(self.max_abs_logit_seen, 4),
            "items": [item.to_dict() for item in self.items],
        }
