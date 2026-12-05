"""M3: SQLite WAL viral topic half-life decay and half-open lifecycle clock."""

from __future__ import annotations

from .contracts import (
    DecayConfig,
    TopicDecayEvaluation,
    TopicLifecycleSpec,
    TopicUpdateSummary,
)
from .service import ViralDecayClockService

__all__ = [
    "DecayConfig",
    "TopicDecayEvaluation",
    "TopicLifecycleSpec",
    "TopicUpdateSummary",
    "ViralDecayClockService",
]
