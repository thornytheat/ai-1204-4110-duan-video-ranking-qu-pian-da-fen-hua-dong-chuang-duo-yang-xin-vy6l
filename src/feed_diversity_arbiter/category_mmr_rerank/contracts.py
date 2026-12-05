"""Public data contracts for M5 sliding-window category MMR reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MmrConfig:
    """Sliding-window category dispersion and MMR relevance/diversity tradeoff."""

    lambda_relevance: float = 0.72
    sliding_window_size: int = 4
    max_same_category_in_window: int = 2
    max_consecutive_same_category: int = 1

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> MmrConfig:
        return cls(
            lambda_relevance=float(raw.get("lambda_relevance", 0.72)),
            sliding_window_size=int(raw.get("sliding_window_size", 4)),
            max_same_category_in_window=int(raw.get("max_same_category_in_window", 2)),
            max_consecutive_same_category=int(raw.get("max_consecutive_same_category", 1)),
        )


@dataclass(frozen=True)
class MmrCandidate:
    """Scored candidate with viral decay and fatigue applied entering MMR reranking."""

    item_id: str
    author_id: str
    primary_category: str
    topic_id: str
    debiased_score: float
    multi_obj_score: float
    decay_multiplier: float
    fatigue_multiplier: float
    effective_score: float
    tags: tuple[str, ...] = ()
    is_cold_creator: bool = False
    creator_tier: str = "established"
    relevance_label: float = 0.0
    prior_author_hits: int = 0


@dataclass(frozen=True)
class RankedSlateEntry:
    """Single selected item in the MMR-diversified slate."""

    rank_pos: int
    item_id: str
    author_id: str
    primary_category: str
    topic_id: str
    debiased_score: float
    multi_obj_score: float
    decay_multiplier: float
    fatigue_multiplier: float
    mmr_score: float
    redundancy_penalty: float
    effective_score: float
    tags: tuple[str, ...] = ()
    is_cold_creator: bool = False
    creator_tier: str = "established"
    relevance_label: float = 0.0
    relaxed_constraint: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_pos": self.rank_pos,
            "item_id": self.item_id,
            "author_id": self.author_id,
            "primary_category": self.primary_category,
            "topic_id": self.topic_id,
            "debiased_score": round(self.debiased_score, 6),
            "multi_obj_score": round(self.multi_obj_score, 6),
            "decay_multiplier": round(self.decay_multiplier, 6),
            "fatigue_multiplier": round(self.fatigue_multiplier, 6),
            "mmr_score": round(self.mmr_score, 6),
            "redundancy_penalty": round(self.redundancy_penalty, 6),
            "final_score": round(self.effective_score, 6),
            "is_cold_creator": self.is_cold_creator,
            "creator_tier": self.creator_tier,
            "relaxed_constraint": self.relaxed_constraint,
        }


@dataclass(frozen=True)
class SlateQualityMetrics:
    """TRAP-43 safe ranking and diversity metrics over a finalized or empty slate."""

    ndcg_at_k: float
    ilad_score: float
    category_entropy: float
    gini_category: float
    unique_categories: int
    unique_authors: int
    max_window_category_count: int
    metric_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "ilad_score": round(self.ilad_score, 6),
            "category_entropy": round(self.category_entropy, 6),
            "gini_category": round(self.gini_category, 6),
            "unique_categories": self.unique_categories,
            "unique_authors": self.unique_authors,
            "max_window_category_count": self.max_window_category_count,
            "metric_status": self.metric_status,
        }


@dataclass(frozen=True)
class MmrRerankResult:
    """Complete output of M5 sliding-window category MMR reranking."""

    entries: tuple[RankedSlateEntry, ...]
    metrics: SlateQualityMetrics
    relaxed_slots: int
    dropped_candidates: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_count": len(self.entries),
            "relaxed_slots": self.relaxed_slots,
            "dropped_candidates": self.dropped_candidates,
            "metrics": self.metrics.to_dict(),
            "entries": [entry.to_dict() for entry in self.entries],
        }
