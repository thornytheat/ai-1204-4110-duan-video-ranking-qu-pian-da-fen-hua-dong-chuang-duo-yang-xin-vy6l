"""M5: Sliding-window category MMR reranker with zero-positive safe metrics."""

from __future__ import annotations

from .contracts import (
    MmrCandidate,
    MmrConfig,
    MmrRerankResult,
    RankedSlateEntry,
    SlateQualityMetrics,
)
from .service import CategoryMmrRerankService

__all__ = [
    "CategoryMmrRerankService",
    "MmrCandidate",
    "MmrConfig",
    "MmrRerankResult",
    "RankedSlateEntry",
    "SlateQualityMetrics",
]
