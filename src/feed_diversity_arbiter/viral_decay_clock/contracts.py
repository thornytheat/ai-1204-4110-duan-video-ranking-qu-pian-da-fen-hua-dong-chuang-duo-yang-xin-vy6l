"""Public data contracts for M3 viral topic half-life and lifecycle clock."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DecayConfig:
    """Bounds and defaults for exponential half-life hot-topic boosts."""

    default_half_life_sec: float = 7200.0
    max_boost_multiplier: float = 1.65
    min_boost_multiplier: float = 1.0
    velocity_damp_coef: float = 0.08

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> DecayConfig:
        return cls(
            default_half_life_sec=float(raw.get("default_half_life_sec", 7200.0)),
            max_boost_multiplier=float(raw.get("max_boost_multiplier", 1.65)),
            min_boost_multiplier=float(raw.get("min_boost_multiplier", 1.0)),
            velocity_damp_coef=float(raw.get("velocity_damp_coef", 0.08)),
        )


@dataclass(frozen=True)
class TopicLifecycleSpec:
    """Trending topic lifecycle defined on half-open freshness window [publish_ts, expire_ts)."""

    topic_id: str
    label: str
    publish_ts: float
    expire_ts: float
    half_life_sec: float
    peak_boost: float
    heat_velocity: float = 0.0
    updated_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "label": self.label,
            "publish_ts": self.publish_ts,
            "expire_ts": self.expire_ts,
            "half_life_sec": self.half_life_sec,
            "peak_boost": round(self.peak_boost, 6),
            "heat_velocity": round(self.heat_velocity, 6),
            "updated_ts": self.updated_ts,
        }


@dataclass(frozen=True)
class TopicDecayEvaluation:
    """Evaluated freshness status and score multiplier for a topic at query_ts."""

    topic_id: str
    query_ts: float
    lifecycle_state: str
    elapsed_sec: float
    remaining_sec: float
    decay_fraction: float
    decay_multiplier: float
    window_bounds: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "query_ts": self.query_ts,
            "lifecycle_state": self.lifecycle_state,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "remaining_sec": round(self.remaining_sec, 4),
            "decay_fraction": round(self.decay_fraction, 6),
            "decay_multiplier": round(self.decay_multiplier, 6),
            "window_bounds": list(self.window_bounds) if self.window_bounds else None,
        }


@dataclass(frozen=True)
class TopicUpdateSummary:
    """Result returned after persisting a batch of viral topic lifecycle updates."""

    upserted_count: int
    topic_ids: tuple[str, ...]
    updated_ts: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "upserted_count": self.upserted_count,
            "topic_ids": list(self.topic_ids),
            "updated_ts": self.updated_ts,
        }
