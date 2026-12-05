"""SQLite WAL service facade for M3 viral topic half-life decay clock."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..core import SlateDatabase
from .contracts import (
    DecayConfig,
    TopicDecayEvaluation,
    TopicLifecycleSpec,
    TopicUpdateSummary,
)
from .halflife_clock import compute_topic_decay, validate_topic_spec


class ViralDecayClockService:
    """Persists and evaluates hot-topic lifecycle windows in SQLite WAL."""

    def __init__(self, db: SlateDatabase, config: DecayConfig | None = None) -> None:
        self.db = db
        self.config = config or DecayConfig()

    @classmethod
    def from_config_dict(cls, db: SlateDatabase, raw_cfg: Mapping[str, Any]) -> ViralDecayClockService:
        section = dict(raw_cfg.get("viral_decay", raw_cfg))
        return cls(db=db, config=DecayConfig.from_mapping(section))

    def parse_topic_specs(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        default_updated_ts: float = 0.0,
    ) -> list[TopicLifecycleSpec]:
        specs: list[TopicLifecycleSpec] = []
        for row in rows:
            spec = TopicLifecycleSpec(
                topic_id=str(row.get("topic_id", "")).strip(),
                label=str(row.get("label", row.get("topic_id", "unknown"))),
                publish_ts=float(row["publish_ts"]),
                expire_ts=float(row["expire_ts"]),
                half_life_sec=float(row.get("half_life_sec", self.config.default_half_life_sec)),
                peak_boost=float(row.get("peak_boost", 1.25)),
                heat_velocity=float(row.get("heat_velocity", 0.0)),
                updated_ts=float(row.get("updated_ts", default_updated_ts)),
            )
            validate_topic_spec(spec, self.config)
            specs.append(spec)
        return specs

    def upsert_topics(
        self,
        specs: Sequence[TopicLifecycleSpec],
        *,
        updated_ts: float | None = None,
    ) -> TopicUpdateSummary:
        """Persist or refresh topic half-life lifecycle records in SQLite WAL."""
        for spec in specs:
            validate_topic_spec(spec, self.config)
        effective_ts = updated_ts if updated_ts is not None else max((s.updated_ts for s in specs), default=0.0)
        with self.db.transaction() as conn:
            for spec in specs:
                ts_val = effective_ts if updated_ts is not None else spec.updated_ts
                conn.execute(
                    """
                    INSERT INTO viral_topics (
                        topic_id, label, publish_ts, expire_ts,
                        half_life_sec, peak_boost, heat_velocity, updated_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(topic_id) DO UPDATE SET
                        label = excluded.label,
                        publish_ts = excluded.publish_ts,
                        expire_ts = excluded.expire_ts,
                        half_life_sec = excluded.half_life_sec,
                        peak_boost = excluded.peak_boost,
                        heat_velocity = excluded.heat_velocity,
                        updated_ts = excluded.updated_ts
                    """,
                    (
                        spec.topic_id,
                        spec.label,
                        spec.publish_ts,
                        spec.expire_ts,
                        spec.half_life_sec,
                        spec.peak_boost,
                        spec.heat_velocity,
                        ts_val,
                    ),
                )
        return TopicUpdateSummary(
            upserted_count=len(specs),
            topic_ids=tuple(spec.topic_id for spec in specs),
            updated_ts=effective_ts,
        )

    def get_topic(self, topic_id: str) -> TopicLifecycleSpec | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM viral_topics WHERE topic_id = ?",
                (topic_id,),
            ).fetchone()
        if row is None:
            return None
        return TopicLifecycleSpec(
            topic_id=str(row["topic_id"]),
            label=str(row["label"]),
            publish_ts=float(row["publish_ts"]),
            expire_ts=float(row["expire_ts"]),
            half_life_sec=float(row["half_life_sec"]),
            peak_boost=float(row["peak_boost"]),
            heat_velocity=float(row["heat_velocity"]),
            updated_ts=float(row["updated_ts"]),
        )

    def list_topics(self) -> list[TopicLifecycleSpec]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM viral_topics ORDER BY publish_ts DESC, topic_id ASC").fetchall()
        return [
            TopicLifecycleSpec(
                topic_id=str(row["topic_id"]),
                label=str(row["label"]),
                publish_ts=float(row["publish_ts"]),
                expire_ts=float(row["expire_ts"]),
                half_life_sec=float(row["half_life_sec"]),
                peak_boost=float(row["peak_boost"]),
                heat_velocity=float(row["heat_velocity"]),
                updated_ts=float(row["updated_ts"]),
            )
            for row in rows
        ]

    def evaluate_topic(self, topic_id: str, *, query_ts: float) -> TopicDecayEvaluation:
        """Evaluate persisted topic decay multiplier; unknown or neutral topics yield 1.0."""
        if not topic_id or topic_id == "none":
            return TopicDecayEvaluation(
                topic_id=topic_id or "none",
                query_ts=query_ts,
                lifecycle_state="neutral",
                elapsed_sec=0.0,
                remaining_sec=0.0,
                decay_fraction=0.0,
                decay_multiplier=self.config.min_boost_multiplier,
                window_bounds=None,
            )
        spec = self.get_topic(topic_id)
        if spec is None:
            return TopicDecayEvaluation(
                topic_id=topic_id,
                query_ts=query_ts,
                lifecycle_state="unregistered",
                elapsed_sec=0.0,
                remaining_sec=0.0,
                decay_fraction=0.0,
                decay_multiplier=self.config.min_boost_multiplier,
                window_bounds=None,
            )
        return compute_topic_decay(spec, query_ts=query_ts, config=self.config)

    def evaluate_many(self, topic_ids: Sequence[str], *, query_ts: float) -> dict[str, TopicDecayEvaluation]:
        """Batch-evaluate unique topic IDs against SQLite WAL state."""
        results: dict[str, TopicDecayEvaluation] = {}
        for tid in sorted(set(topic_ids)):
            results[tid] = self.evaluate_topic(tid, query_ts=query_ts)
        return results
