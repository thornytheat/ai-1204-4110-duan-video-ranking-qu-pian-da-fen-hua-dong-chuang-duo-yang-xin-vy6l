"""SQLite WAL service facade for M4 rolling-window author and topic frequency capper."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..core import FeedValidationError, SlateDatabase
from .contracts import (
    AuthorCapConfig,
    CapDecision,
    ExposureRecord,
    SpacingViolation,
    WindowExposureSnapshot,
)
from .sliding_cap_guard import (
    check_in_slate_spacing,
    evaluate_historical_cap,
    validate_cap_config,
    verify_slate_spacing_compliance,
)


class AuthorWindowCapService:
    """Reads and updates SQLite WAL author/topic exposure windows and enforces spacing."""

    def __init__(self, db: SlateDatabase, config: AuthorCapConfig | None = None) -> None:
        self.db = db
        self.config = config or AuthorCapConfig()
        validate_cap_config(self.config)

    @classmethod
    def from_config_dict(cls, db: SlateDatabase, raw_cfg: Mapping[str, Any]) -> AuthorWindowCapService:
        section = dict(raw_cfg.get("author_window_cap", raw_cfg))
        return cls(db=db, config=AuthorCapConfig.from_mapping(section))

    def load_window_snapshot(self, user_id: str, *, request_ts: float) -> WindowExposureSnapshot:
        """Query still-effective exposures in half-open lookback [request_ts - lookback_sec, request_ts).

        Impressions already invalidated by an M8 recycle order (recycle_id IS NOT NULL) are
        excluded so author/topic frequency caps recompute against remaining valid exposures.
        """
        if not user_id or not user_id.strip():
            raise FeedValidationError("user_id must be non-empty")
        window_start = request_ts - self.config.lookback_sec
        author_counts: dict[str, int] = {}
        topic_counts: dict[str, int] = {}
        total = 0

        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT author_id, topic_id
                FROM author_impressions
                WHERE user_id = ? AND served_ts >= ? AND served_ts < ?
                    AND recycle_id IS NULL
                """,
                (user_id, window_start, request_ts),
            ).fetchall()

        for row in rows:
            total += 1
            aid = str(row["author_id"])
            tid = str(row["topic_id"])
            author_counts[aid] = author_counts.get(aid, 0) + 1
            if tid and tid != "none":
                topic_counts[tid] = topic_counts.get(tid, 0) + 1

        return WindowExposureSnapshot(
            user_id=user_id,
            window_start_ts=window_start,
            window_end_ts=request_ts,
            author_counts=author_counts,
            topic_counts=topic_counts,
            total_impressions=total,
        )

    def evaluate_candidate(
        self,
        *,
        item_id: str,
        author_id: str,
        topic_id: str,
        snapshot: WindowExposureSnapshot,
    ) -> CapDecision:
        return evaluate_historical_cap(
            item_id=item_id,
            author_id=author_id,
            topic_id=topic_id,
            snapshot=snapshot,
            config=self.config,
        )

    def check_slot_spacing(
        self,
        *,
        selected_authors: Sequence[str],
        selected_topics: Sequence[str],
        candidate_author: str,
        candidate_topic: str,
        in_slate_author_counts: dict[str, int] | None = None,
        prior_author_hits: int = 0,
    ) -> SpacingViolation:
        return check_in_slate_spacing(
            selected_authors=selected_authors,
            selected_topics=selected_topics,
            candidate_author=candidate_author,
            candidate_topic=candidate_topic,
            config=self.config,
            in_slate_author_counts=in_slate_author_counts,
            prior_author_hits=prior_author_hits,
        )

    def record_impressions(self, records: Sequence[ExposureRecord]) -> int:
        """Persist served impressions to SQLite WAL to update rolling-window frequency caps."""
        if not records:
            return 0
        with self.db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO author_impressions (
                    user_id, author_id, topic_id, item_id, slot_index, served_ts, slate_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        rec.user_id,
                        rec.author_id,
                        rec.topic_id,
                        rec.item_id,
                        rec.slot_index,
                        rec.served_ts,
                        rec.slate_id,
                    )
                    for rec in records
                ],
            )
        return len(records)

    def audit_slate_spacing(
        self,
        authors: Sequence[str],
        topics: Sequence[str],
    ) -> dict[str, int]:
        return verify_slate_spacing_compliance(authors, topics, self.config)
