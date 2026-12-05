"""Service facade for M5 sliding-window category MMR reranking."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..author_window_cap.service import AuthorWindowCapService
from .contracts import (
    MmrCandidate,
    MmrConfig,
    MmrRerankResult,
    RankedSlateEntry,
    SlateQualityMetrics,
)
from .windowed_mmr_engine import (
    compute_safe_slate_metrics,
    run_sliding_window_mmr,
    validate_mmr_config,
)


class CategoryMmrRerankService:
    """Public service running sliding-window MMR with optional M4 author spacing checks."""

    def __init__(
        self,
        config: MmrConfig | None = None,
        author_cap_service: AuthorWindowCapService | None = None,
    ) -> None:
        self.config = config or MmrConfig()
        validate_mmr_config(self.config)
        self.author_cap_service = author_cap_service

    @classmethod
    def from_config_dict(
        cls,
        raw_cfg: Mapping[str, Any],
        author_cap_service: AuthorWindowCapService | None = None,
    ) -> CategoryMmrRerankService:
        section = dict(raw_cfg.get("category_mmr", raw_cfg))
        return cls(
            config=MmrConfig.from_mapping(section),
            author_cap_service=author_cap_service,
        )

    def rerank(
        self,
        candidates: Sequence[MmrCandidate],
        *,
        slate_size: int,
    ) -> MmrRerankResult:
        """Select a diversified slate respecting sliding-window category caps and M4 spacing."""
        spacing_predicate = None
        if self.author_cap_service is not None:
            cap_svc = self.author_cap_service

            def _check(
                selected_authors: list[str],
                selected_topics: list[str],
                cand: MmrCandidate,
                in_slate_counts: dict[str, int],
            ) -> bool:
                verdict = cap_svc.check_slot_spacing(
                    selected_authors=selected_authors,
                    selected_topics=selected_topics,
                    candidate_author=cand.author_id,
                    candidate_topic=cand.topic_id,
                    in_slate_author_counts=in_slate_counts,
                    prior_author_hits=cand.prior_author_hits,
                )
                return verdict.allowed

            spacing_predicate = _check

        return run_sliding_window_mmr(
            candidates,
            slate_size=slate_size,
            config=self.config,
            spacing_predicate=spacing_predicate,
        )

    def evaluate_metrics(
        self,
        entries: Sequence[RankedSlateEntry],
        all_pool: Sequence[MmrCandidate],
    ) -> SlateQualityMetrics:
        """Compute TRAP-43 safe ranking and diversity metrics for an existing slate."""
        return compute_safe_slate_metrics(entries, all_pool, self.config.sliding_window_size)
