"""Service facade for M1 IPS debiasing and heterogeneous engagement fusion."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..core import FeedValidationError
from .contracts import (
    EngagementEvent,
    IpsDebiasBatchResult,
    IpsDebiasConfig,
    RawCandidateSignal,
)
from .propensity_fuser import run_ips_debias_and_fusion


class IpsBiasCorrectorService:
    """Facade exposing causal IPS debiasing and scale-invariant rank fusion."""

    def __init__(self, config: IpsDebiasConfig | None = None) -> None:
        self.config = config or IpsDebiasConfig()

    @classmethod
    def from_config_dict(cls, raw_cfg: Mapping[str, Any]) -> IpsBiasCorrectorService:
        section = dict(raw_cfg.get("ips_debias", raw_cfg))
        return cls(config=IpsDebiasConfig.from_mapping(section))

    def parse_candidates(self, rows: Sequence[Mapping[str, Any]]) -> list[RawCandidateSignal]:
        """Parse and validate raw JSON candidate mappings into typed records."""
        parsed: list[RawCandidateSignal] = []
        seen_ids: set[str] = set()
        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise FeedValidationError(f"Candidate at index {idx} must be a mapping")
            item_id = str(row.get("item_id", "")).strip()
            if not item_id:
                raise FeedValidationError(f"Candidate at index {idx} missing item_id")
            is_padding = bool(row.get("is_padding", False))
            if not is_padding and item_id in seen_ids:
                raise FeedValidationError(f"Duplicate non-padding item_id: {item_id}")
            if not is_padding:
                seen_ids.add(item_id)

            raw_events = row.get("history_events") or ()
            events: list[EngagementEvent] = []
            for ev in raw_events:
                if not isinstance(ev, Mapping):
                    continue
                events.append(
                    EngagementEvent(
                        item_id=str(ev.get("item_id", item_id)),
                        event_ts=float(ev.get("event_ts", 0.0)),
                        shown_position=int(ev.get("shown_position", 1)),
                        finish_rate=float(ev.get("finish_rate", 0.0)),
                        like_rate=float(ev.get("like_rate", 0.0)),
                        share_rate=float(ev.get("share_rate", 0.0)),
                        comment_rate=float(ev.get("comment_rate", 0.0)),
                        is_post_impression=bool(ev.get("is_post_impression", False)),
                    )
                )

            raw_tags = row.get("tags") or ()
            tags = tuple(str(tag).strip().lower() for tag in raw_tags if str(tag).strip())
            parsed.append(
                RawCandidateSignal(
                    item_id=item_id,
                    author_id=str(row.get("author_id", "unknown_author")),
                    primary_category=str(row.get("primary_category", "general")),
                    topic_id=str(row.get("topic_id", "none")),
                    logged_position=max(1, int(row.get("logged_position", idx + 1))),
                    finish_rate=float(row.get("finish_rate", 0.0)),
                    like_rate=float(row.get("like_rate", 0.0)),
                    share_rate=float(row.get("share_rate", 0.0)),
                    comment_rate=float(row.get("comment_rate", 0.0)),
                    ctr_logit=float(row.get("ctr_logit", 0.0)),
                    watchtime_logit=float(row.get("watchtime_logit", 0.0)),
                    duration_sec=max(1.0, float(row.get("duration_sec", 30.0))),
                    tags=tags,
                    is_cold_creator=bool(row.get("is_cold_creator", False)),
                    creator_tier=str(row.get("creator_tier", "established")),
                    relevance_label=float(row.get("relevance_label", 0.0)),
                    is_padding=is_padding,
                    history_events=tuple(events),
                )
            )
        return parsed

    def debias_and_fuse(
        self,
        candidates: Sequence[RawCandidateSignal],
        *,
        request_ts: float,
    ) -> IpsDebiasBatchResult:
        """Debias position propensity and fuse multi-channel engagement ranks."""
        return run_ips_debias_and_fusion(candidates, request_ts=request_ts, config=self.config)

    def debias_from_dicts(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        request_ts: float,
    ) -> IpsDebiasBatchResult:
        """Convenience entrypoint parsing raw dicts before debiasing."""
        parsed = self.parse_candidates(rows)
        return self.debias_and_fuse(parsed, request_ts=request_ts)
