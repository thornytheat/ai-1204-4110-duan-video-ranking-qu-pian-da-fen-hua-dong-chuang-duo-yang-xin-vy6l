"""Half-open freshness window (TRAP-23) and exponential half-life decay clock."""

from __future__ import annotations

import math
from typing import Sequence

from ..core import ClockWindowError, FeedValidationError
from .contracts import DecayConfig, TopicDecayEvaluation, TopicLifecycleSpec


def validate_topic_spec(spec: TopicLifecycleSpec, config: DecayConfig) -> None:
    """Validate half-open window invariants and positive half-life parameters."""
    if not spec.topic_id or not spec.topic_id.strip():
        raise FeedValidationError("topic_id must be non-empty")
    if not (math.isfinite(spec.publish_ts) and math.isfinite(spec.expire_ts)):
        raise ClockWindowError("publish_ts and expire_ts must be finite timestamps")
    if spec.expire_ts <= spec.publish_ts:
        raise ClockWindowError(
            f"Half-open window [{spec.publish_ts}, {spec.expire_ts}) must satisfy expire_ts > publish_ts",
            details={"topic_id": spec.topic_id, "publish_ts": spec.publish_ts, "expire_ts": spec.expire_ts},
        )
    if not math.isfinite(spec.half_life_sec) or spec.half_life_sec <= 0.0:
        raise ClockWindowError(
            f"half_life_sec must be strictly positive for topic {spec.topic_id}",
            details={"half_life_sec": spec.half_life_sec},
        )
    if not math.isfinite(spec.peak_boost) or spec.peak_boost < config.min_boost_multiplier:
        raise ClockWindowError(
            f"peak_boost must be >= {config.min_boost_multiplier}",
            details={"peak_boost": spec.peak_boost},
        )


def is_within_half_open_window(query_ts: float, publish_ts: float, expire_ts: float) -> bool:
    """TRAP-23: Half-open membership check publish_ts <= query_ts < expire_ts.

    Exact boundary query_ts == expire_ts is excluded so consecutive windows
    [t0, t1) and [t1, t2) never overlap or double-boost the same event timestamp.
    """
    return publish_ts <= query_ts < expire_ts


def compute_topic_decay(
    spec: TopicLifecycleSpec,
    query_ts: float,
    config: DecayConfig,
) -> TopicDecayEvaluation:
    """Evaluate topic lifecycle state and exponential half-life boost at query_ts."""
    if not math.isfinite(query_ts):
        raise ClockWindowError("query_ts must be a finite timestamp")
    validate_topic_spec(spec, config)

    if query_ts < spec.publish_ts:
        return TopicDecayEvaluation(
            topic_id=spec.topic_id,
            query_ts=query_ts,
            lifecycle_state="scheduled",
            elapsed_sec=0.0,
            remaining_sec=spec.expire_ts - spec.publish_ts,
            decay_fraction=0.0,
            decay_multiplier=config.min_boost_multiplier,
            window_bounds=(spec.publish_ts, spec.expire_ts),
        )

    if not is_within_half_open_window(query_ts, spec.publish_ts, spec.expire_ts):
        return TopicDecayEvaluation(
            topic_id=spec.topic_id,
            query_ts=query_ts,
            lifecycle_state="expired",
            elapsed_sec=query_ts - spec.publish_ts,
            remaining_sec=0.0,
            decay_fraction=0.0,
            decay_multiplier=config.min_boost_multiplier,
            window_bounds=(spec.publish_ts, spec.expire_ts),
        )

    elapsed = query_ts - spec.publish_ts
    remaining = spec.expire_ts - query_ts
    half_lives_elapsed = elapsed / spec.half_life_sec
    base_decay = math.pow(0.5, half_lives_elapsed)

    # Positive heat velocity gently slows decay; negative velocity accelerates fade-out.
    velocity_shift = max(-0.35, min(0.35, spec.heat_velocity * config.velocity_damp_coef))
    effective_decay = max(0.0, min(1.0, base_decay * (1.0 + velocity_shift)))

    clamped_peak = min(config.max_boost_multiplier, max(config.min_boost_multiplier, spec.peak_boost))
    boost_delta = clamped_peak - config.min_boost_multiplier
    multiplier = config.min_boost_multiplier + boost_delta * effective_decay
    multiplier = max(config.min_boost_multiplier, min(config.max_boost_multiplier, multiplier))

    state = "peak" if half_lives_elapsed < 0.25 else ("decaying" if effective_decay >= 0.25 else "tail")
    return TopicDecayEvaluation(
        topic_id=spec.topic_id,
        query_ts=query_ts,
        lifecycle_state=state,
        elapsed_sec=elapsed,
        remaining_sec=remaining,
        decay_fraction=effective_decay,
        decay_multiplier=multiplier,
        window_bounds=(spec.publish_ts, spec.expire_ts),
    )


def partition_window_overlap_free(
    specs: Sequence[TopicLifecycleSpec],
    query_ts: float,
    config: DecayConfig,
) -> list[TopicDecayEvaluation]:
    """Evaluate multiple lifecycle specs at query_ts; adjacent [a, b) and [b, c) never double-fire."""
    active_results: list[TopicDecayEvaluation] = []
    for spec in specs:
        evaluation = compute_topic_decay(spec, query_ts, config)
        if evaluation.lifecycle_state in {"peak", "decaying", "tail"}:
            active_results.append(evaluation)
    return active_results
