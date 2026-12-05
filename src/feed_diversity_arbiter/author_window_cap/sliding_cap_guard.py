"""Pure rolling-window frequency cap and in-slate spacing logic for M4."""

from __future__ import annotations

import math
from typing import Sequence

from ..core import FeedValidationError
from .contracts import (
    AuthorCapConfig,
    CapDecision,
    SpacingViolation,
    WindowExposureSnapshot,
)


def validate_cap_config(config: AuthorCapConfig) -> None:
    """Ensure rolling-window thresholds and slot gaps are well-formed."""
    if not math.isfinite(config.lookback_sec) or config.lookback_sec <= 0.0:
        raise FeedValidationError("lookback_sec must be finite and positive")
    if config.max_author_impressions_in_window < 1:
        raise FeedValidationError("max_author_impressions_in_window must be >= 1")
    if config.max_topic_impressions_in_window < 1:
        raise FeedValidationError("max_topic_impressions_in_window must be >= 1")
    if config.min_author_slot_gap < 0 or config.min_topic_slot_gap < 0:
        raise FeedValidationError("slot gaps must be non-negative")
    if not (0.0 <= config.soft_fatigue_penalty < 1.0):
        raise FeedValidationError("soft_fatigue_penalty must lie in [0.0, 1.0)")


def evaluate_historical_cap(
    *,
    item_id: str,
    author_id: str,
    topic_id: str,
    snapshot: WindowExposureSnapshot,
    config: AuthorCapConfig,
) -> CapDecision:
    """Decide whether a candidate passes rolling-window author/topic caps and compute fatigue."""
    validate_cap_config(config)
    author_hits = snapshot.author_counts.get(author_id, 0)
    topic_hits = 0 if (not topic_id or topic_id == "none") else snapshot.topic_counts.get(topic_id, 0)

    if author_hits >= config.max_author_impressions_in_window:
        return CapDecision(
            item_id=item_id,
            author_id=author_id,
            topic_id=topic_id,
            allowed=False,
            fatigue_multiplier=0.0,
            prior_author_hits=author_hits,
            prior_topic_hits=topic_hits,
            reason="author_window_cap_reached",
        )

    if topic_id and topic_id != "none" and topic_hits >= config.max_topic_impressions_in_window:
        return CapDecision(
            item_id=item_id,
            author_id=author_id,
            topic_id=topic_id,
            allowed=False,
            fatigue_multiplier=0.0,
            prior_author_hits=author_hits,
            prior_topic_hits=topic_hits,
            reason="topic_window_cap_reached",
        )

    penalty_steps = author_hits + (0.5 * topic_hits if topic_id and topic_id != "none" else 0.0)
    fatigue = math.pow(1.0 - config.soft_fatigue_penalty, penalty_steps)
    reason = "soft_fatigue_applied" if penalty_steps > 0.0 else "clear"
    return CapDecision(
        item_id=item_id,
        author_id=author_id,
        topic_id=topic_id,
        allowed=True,
        fatigue_multiplier=max(0.2, min(1.0, fatigue)),
        prior_author_hits=author_hits,
        prior_topic_hits=topic_hits,
        reason=reason,
    )


def check_in_slate_spacing(
    *,
    selected_authors: Sequence[str],
    selected_topics: Sequence[str],
    candidate_author: str,
    candidate_topic: str,
    config: AuthorCapConfig,
    in_slate_author_counts: dict[str, int] | None = None,
    prior_author_hits: int = 0,
) -> SpacingViolation:
    """Enforce author and topic minimum slot gaps plus combined author window quota inside a slate."""
    next_slot = len(selected_authors)

    if in_slate_author_counts is not None:
        projected_author_total = prior_author_hits + in_slate_author_counts.get(candidate_author, 0) + 1
        if projected_author_total > config.max_author_impressions_in_window:
            return SpacingViolation(
                allowed=False,
                violated_rule="author_combined_quota",
                last_seen_slot=None,
                required_gap=config.min_author_slot_gap,
            )

    if config.min_author_slot_gap > 0:
        for slot_idx in range(len(selected_authors) - 1, -1, -1):
            if selected_authors[slot_idx] == candidate_author:
                if (next_slot - slot_idx) <= config.min_author_slot_gap:
                    return SpacingViolation(
                        allowed=False,
                        violated_rule="author_slot_gap",
                        last_seen_slot=slot_idx,
                        required_gap=config.min_author_slot_gap,
                    )
                break

    if candidate_topic and candidate_topic != "none" and config.min_topic_slot_gap > 0:
        for slot_idx in range(len(selected_topics) - 1, -1, -1):
            if selected_topics[slot_idx] == candidate_topic:
                if (next_slot - slot_idx) <= config.min_topic_slot_gap:
                    return SpacingViolation(
                        allowed=False,
                        violated_rule="topic_slot_gap",
                        last_seen_slot=slot_idx,
                        required_gap=config.min_topic_slot_gap,
                    )
                break

    return SpacingViolation(
        allowed=True,
        violated_rule="none",
        last_seen_slot=None,
        required_gap=0,
    )


def verify_slate_spacing_compliance(
    authors: Sequence[str],
    topics: Sequence[str],
    config: AuthorCapConfig,
) -> dict[str, int]:
    """Audit a finalized slate and count any author or topic slot-gap violations."""
    author_violations = 0
    topic_violations = 0
    last_author: dict[str, int] = {}
    last_topic: dict[str, int] = {}

    for idx, author in enumerate(authors):
        if author in last_author and (idx - last_author[author]) <= config.min_author_slot_gap:
            author_violations += 1
        last_author[author] = idx

    for idx, topic in enumerate(topics):
        if topic and topic != "none":
            if topic in last_topic and (idx - last_topic[topic]) <= config.min_topic_slot_gap:
                topic_violations += 1
            last_topic[topic] = idx

    return {
        "author_spacing_violations": author_violations,
        "topic_spacing_violations": topic_violations,
    }
