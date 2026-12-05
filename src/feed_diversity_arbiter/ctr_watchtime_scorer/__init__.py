"""M2: Log-sum-exp stabilized multi-objective CTR and watchtime scorer."""

from __future__ import annotations

from .contracts import (
    BatchScoreReport,
    MultiObjectiveInput,
    ScoredCandidate,
    ScorerConfig,
)
from .service import CtrWatchtimeScorerService

__all__ = [
    "BatchScoreReport",
    "CtrWatchtimeScorerService",
    "MultiObjectiveInput",
    "ScoredCandidate",
    "ScorerConfig",
]
