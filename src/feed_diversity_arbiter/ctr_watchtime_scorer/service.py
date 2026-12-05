"""Service facade for M2 stabilized multi-objective CTR and watchtime scorer."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..ips_bias_corrector.contracts import DebiasedCandidate
from .contracts import BatchScoreReport, MultiObjectiveInput, ScoredCandidate, ScorerConfig
from .stabilized_logit_scorer import score_candidate_batch


class CtrWatchtimeScorerService:
    """Public service computing numerically stable, padding-invariant CTR + watchtime scores."""

    def __init__(self, config: ScorerConfig | None = None) -> None:
        self.config = config or ScorerConfig()

    @classmethod
    def from_config_dict(cls, raw_cfg: Mapping[str, Any]) -> CtrWatchtimeScorerService:
        section = dict(raw_cfg.get("ctr_watchtime", raw_cfg))
        return cls(config=ScorerConfig.from_mapping(section))

    def score_debiased_candidates(
        self,
        candidates: Sequence[DebiasedCandidate],
    ) -> BatchScoreReport:
        """Convert M1 DebiasedCandidate records and compute stabilized multi-objective scores."""
        inputs = [
            MultiObjectiveInput(
                item_id=cand.item_id,
                author_id=cand.author_id,
                primary_category=cand.primary_category,
                topic_id=cand.topic_id,
                ctr_logit=cand.ctr_logit,
                watchtime_logit=cand.watchtime_logit,
                debiased_score=cand.debiased_score,
                duration_sec=cand.duration_sec,
                tags=cand.tags,
                is_cold_creator=cand.is_cold_creator,
                creator_tier=cand.creator_tier,
                relevance_label=cand.relevance_label,
                is_padding=cand.is_padding,
            )
            for cand in candidates
        ]
        return score_candidate_batch(inputs, self.config)

    def score_inputs(self, inputs: Sequence[MultiObjectiveInput]) -> BatchScoreReport:
        """Score explicit MultiObjectiveInput items (including padded batches)."""
        return score_candidate_batch(inputs, self.config)

    def score_single(self, item: MultiObjectiveInput) -> ScoredCandidate:
        """Score one item without batch context for invariance verification."""
        report = score_candidate_batch([item], self.config)
        return report.items[0]

    def verify_padding_invariance(
        self,
        valid_items: Sequence[MultiObjectiveInput],
        padding_items: Sequence[MultiObjectiveInput],
        *,
        tolerance: float = 1e-12,
    ) -> dict[str, Any]:
        """Compare single/clean scoring against a padded batch for TRAP-53 verification."""
        clean_report = score_candidate_batch(valid_items, self.config)
        padded_report = score_candidate_batch(list(valid_items) + list(padding_items), self.config)
        clean_by_id = {it.item_id: it for it in clean_report.valid_items()}
        padded_by_id = {it.item_id: it for it in padded_report.valid_items()}

        max_score_diff = 0.0
        max_softmax_diff = 0.0
        for item_id, clean_item in clean_by_id.items():
            padded_item = padded_by_id[item_id]
            max_score_diff = max(max_score_diff, abs(clean_item.multi_obj_score - padded_item.multi_obj_score))
            max_softmax_diff = max(
                max_softmax_diff,
                abs(clean_item.batch_softmax_share - padded_item.batch_softmax_share),
            )
        return {
            "invariant": max_score_diff <= tolerance and max_softmax_diff <= tolerance,
            "max_score_diff": max_score_diff,
            "max_softmax_diff": max_softmax_diff,
            "valid_count": len(clean_by_id),
            "padding_count": len(padding_items),
        }
