"""SQLite WAL service facade for M8 invalid-exposure recycle orders."""

from __future__ import annotations

import json
import time
from typing import Any, Sequence

from ..core import (
    PersistenceConflictError,
    RecycleOrderNotFoundError,
    RecycleTargetNotFoundError,
    SlateDatabase,
    SlateNotFoundError,
)
from .contracts import (
    STATUS_APPLIED,
    STATUS_NO_EFFECTIVE,
    SCOPE_FULL_SLATE,
    SCOPE_TARGETED_ITEMS,
    ExposureRecycleRequest,
    ExposureRecycleResult,
    RecycledExposureDetail,
)

FULL_SLATE_RULE = "full_slate_all_effective"
TARGETED_RULE = "targeted_items_effective_only"


class ExposureRecycleService:
    """Invalidates ineffective slate impressions while preserving historical slate records.

    Recycle semantics:
      * soft-marking only: ``author_impressions`` rows are tagged, never deleted, so historical
        recommendation slates and their audit payloads stay byte-for-byte intact;
      * idempotent: ``recycle_id`` is a unique order key, retries or duplicate submissions of the
        same order return the first result without applying any change twice;
      * each impression can be reclaimed at most once (unique ledger key);
      * unconfirmed impressions (no persisted row) keep occupying author/topic caps and cold quota;
      * cold-start quota consumed by recycled cold-creator slots is reversed per creator/segment.
    """

    def __init__(self, db: SlateDatabase) -> None:
        self.db = db

    def recycle(self, request: ExposureRecycleRequest) -> ExposureRecycleResult:
        """Process one risk-control recycle order inside a single SQLite WAL transaction."""
        now_ts = time.time()

        with self.db.connect() as conn:
            existing = conn.execute(
                "SELECT recycle_id FROM exposure_recycle_orders WHERE recycle_id = ?",
                (request.recycle_id,),
            ).fetchone()
            if existing is not None:
                replay = True
            else:
                replay = False
                slate_row = conn.execute(
                    "SELECT slate_id, user_id, user_segment FROM feed_slates WHERE slate_id = ?",
                    (request.slate_id,),
                ).fetchone()
                if slate_row is None:
                    raise SlateNotFoundError(
                        f"Historical slate not found: {request.slate_id}",
                        details={"slate_id": request.slate_id, "recycle_id": request.recycle_id},
                    )
                user_id = str(slate_row["user_id"])
                user_segment = str(slate_row["user_segment"])
                effective_rows = self._load_effective_impressions(conn, request)
                if request.scope_mode == SCOPE_TARGETED_ITEMS:
                    resolved_ids = {str(row["item_id"]) for row in effective_rows}
                    unresolved = tuple(
                        iid for iid in dict.fromkeys(request.item_ids) if iid not in resolved_ids
                    )
                    if unresolved:
                        raise RecycleTargetNotFoundError(
                            "Some targeted item_ids have no still-effective exposure on the slate",
                            details={
                                "recycle_id": request.recycle_id,
                                "slate_id": request.slate_id,
                                "unresolved_item_ids": list(unresolved),
                            },
                        )

        if replay:
            return self.get_recycle_order(request.recycle_id, idempotent_replay=True)

        try:
            with self.db.transaction() as tx_conn:
                return self._apply_recycle(
                    tx_conn,
                    request=request,
                    user_id=user_id,
                    user_segment=user_segment,
                    effective_rows=effective_rows,
                    now_ts=now_ts,
                )
        except PersistenceConflictError:
            # Only swallow the conflict when a concurrent first-write actually registered the
            # same order; any other storage conflict must surface unchanged.
            with self.db.connect() as probe:
                winner = probe.execute(
                    "SELECT recycle_id FROM exposure_recycle_orders WHERE recycle_id = ?",
                    (request.recycle_id,),
                ).fetchone()
            if winner is None:
                raise
            return self.get_recycle_order(request.recycle_id, idempotent_replay=True)

    def _load_effective_impressions(
        self,
        conn: Any,
        request: ExposureRecycleRequest,
    ) -> Sequence[Any]:
        """Return still-effective (unrecycled) impressions, enriched with cold-creator flags."""
        base_sql = (
            """
            SELECT ai.id AS impression_id, ai.slate_id, ai.user_id, ai.author_id,
                   ai.topic_id, ai.item_id, ai.slot_index, ai.served_ts,
                   COALESCE(si.is_cold_creator, 0) AS is_cold_creator
            FROM author_impressions ai
            LEFT JOIN slate_items si
                ON si.slate_id = ai.slate_id AND si.rank_pos = ai.slot_index
            WHERE ai.slate_id = ? AND ai.recycle_id IS NULL
            """
        )
        if request.scope_mode == SCOPE_TARGETED_ITEMS:
            placeholders = ",".join("?" for _ in request.item_ids)
            rows = conn.execute(
                base_sql + f" AND ai.item_id IN ({placeholders}) ORDER BY ai.slot_index ASC",
                (request.slate_id, *request.item_ids),
            ).fetchall()
        else:
            rows = conn.execute(
                base_sql + " ORDER BY ai.slot_index ASC",
                (request.slate_id,),
            ).fetchall()
        return rows

    def _apply_recycle(
        self,
        conn: Any,
        *,
        request: ExposureRecycleRequest,
        user_id: str,
        user_segment: str,
        effective_rows: Sequence[Any],
        now_ts: float,
    ) -> ExposureRecycleResult:
        impression_ids = [int(row["impression_id"]) for row in effective_rows]
        recycled = tuple(
            RecycledExposureDetail(
                impression_id=int(row["impression_id"]),
                slate_id=str(row["slate_id"]),
                user_id=str(row["user_id"]),
                author_id=str(row["author_id"]),
                topic_id=str(row["topic_id"]),
                item_id=str(row["item_id"]),
                slot_index=int(row["slot_index"]),
                served_ts=float(row["served_ts"]),
                is_cold_creator=bool(row["is_cold_creator"]),
            )
            for row in effective_rows
        )
        cold_released = sum(1 for d in recycled if d.is_cold_creator)

        status = STATUS_APPLIED if impression_ids else STATUS_NO_EFFECTIVE
        scope_rule, scope_note = self._describe_scope(request, recycled)
        conn.execute(
            """
            INSERT INTO exposure_recycle_orders (
                recycle_id, slate_id, user_id, scope_mode, requested_item_ids, status,
                recycled_exposure_count, cold_quota_released_count, scope_rule, scope_note,
                created_ts, applied_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request.recycle_id,
                request.slate_id,
                user_id,
                request.scope_mode,
                json.dumps(list(request.item_ids), ensure_ascii=False),
                status,
                len(recycled),
                cold_released,
                scope_rule,
                scope_note,
                now_ts,
                now_ts,
            ),
        )

        if impression_ids:
            # Soft-mark impressions; re-check recycle_id IS NULL so an impression can never be
            # reclaimed by two orders even under a race.
            conn.execute(
                f"UPDATE author_impressions SET recycle_id = ?, recycled_ts = ? "
                f"WHERE id IN ({','.join('?' for _ in impression_ids)}) AND recycle_id IS NULL",
                (request.recycle_id, now_ts, *impression_ids),
            )
            conn.executemany(
                """
                INSERT INTO exposure_recycle_ledger (
                    recycle_id, slate_id, impression_id, user_id, author_id, topic_id,
                    item_id, slot_index, served_ts, is_cold_creator, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        request.recycle_id,
                        d.slate_id,
                        d.impression_id,
                        d.user_id,
                        d.author_id,
                        d.topic_id,
                        d.item_id,
                        d.slot_index,
                        d.served_ts,
                        1 if d.is_cold_creator else 0,
                        now_ts,
                    )
                    for d in recycled
                ],
            )
            self._reverse_cold_quota(conn, recycled, user_segment=user_segment)

        remaining = int(
            conn.execute(
                "SELECT COUNT(*) AS c FROM author_impressions WHERE slate_id = ? AND recycle_id IS NULL",
                (request.slate_id,),
            ).fetchone()["c"]
        )
        return ExposureRecycleResult(
            recycle_id=request.recycle_id,
            slate_id=request.slate_id,
            user_id=user_id,
            scope_mode=request.scope_mode,
            status=status,
            idempotent_replay=False,
            requested_item_ids=request.item_ids,
            recycled_exposure_count=len(recycled),
            cold_quota_released_count=cold_released,
            remaining_effective_exposure_count=remaining,
            scope_rule=scope_rule,
            scope_note=scope_note,
            recycled_exposures=recycled,
            created_ts=now_ts,
            applied_ts=now_ts,
        )

    @staticmethod
    def _reverse_cold_quota(conn: Any, recycled: Sequence[RecycledExposureDetail], *, user_segment: str) -> None:
        """Release cold-start quota occupied by recycled cold-creator slots, never below zero."""
        per_creator: dict[str, int] = {}
        for detail in recycled:
            if detail.is_cold_creator:
                per_creator[detail.author_id] = per_creator.get(detail.author_id, 0) + 1
        for creator_id, released in per_creator.items():
            conn.execute(
                """
                UPDATE creator_quota_ledger
                SET allocated_slots = MAX(allocated_slots - ?, 0),
                    consumed_slots = MAX(consumed_slots - ?, 0)
                WHERE creator_id = ? AND user_segment = ?
                """,
                (released, released, creator_id, user_segment),
            )

    @staticmethod
    def _describe_scope(
        request: ExposureRecycleRequest,
        recycled: Sequence[RecycledExposureDetail],
    ) -> tuple[str, str]:
        item_ids = sorted({d.item_id for d in recycled})
        if request.scope_mode == SCOPE_FULL_SLATE:
            rule = FULL_SLATE_RULE
            if recycled:
                note = (
                    "仅填写推荐单号，由系统裁定范围：回收该推荐单全部仍有效曝光，共 "
                    f"{len(recycled)} 条，涉及条目 {', '.join(item_ids)}；已回收与未确认曝光不在范围内。"
                )
            else:
                note = (
                    "仅填写推荐单号，由系统裁定范围：该推荐单没有仍有效曝光（已被回收或未确认），"
                    "本次不释放任何频控与冷启额度。"
                )
        else:
            rule = TARGETED_RULE
            if recycled:
                note = (
                    "按回收单指定条目裁定：仅回收这些条目对应的仍有效曝光，共 "
                    f"{len(recycled)} 条，涉及条目 {', '.join(item_ids)}；单内其他曝光与未确认曝光照常占用。"
                )
            else:
                note = (
                    "按回收单指定条目裁定：指定条目在该推荐单上没有仍有效曝光，"
                    "本次不释放任何频控与冷启额度。"
                )
        if request.note:
            note = f"{note} 风控备注：{request.note}"
        return rule, note

    def get_recycle_order(
        self,
        recycle_id: str,
        *,
        idempotent_replay: bool = False,
    ) -> ExposureRecycleResult:
        """Load a previously applied recycle order with its full verifiable ledger."""
        with self.db.connect() as conn:
            order = conn.execute(
                "SELECT * FROM exposure_recycle_orders WHERE recycle_id = ?",
                (recycle_id,),
            ).fetchone()
            if order is None:
                raise RecycleOrderNotFoundError(
                    f"Recycle order not found: {recycle_id}",
                    details={"recycle_id": recycle_id},
                )
            ledger_rows = conn.execute(
                """
                SELECT impression_id, slate_id, user_id, author_id, topic_id, item_id,
                       slot_index, served_ts, is_cold_creator
                FROM exposure_recycle_ledger
                WHERE recycle_id = ?
                ORDER BY slot_index ASC
                """,
                (recycle_id,),
            ).fetchall()
            remaining_row = conn.execute(
                "SELECT COUNT(*) AS c FROM author_impressions WHERE slate_id = ? AND recycle_id IS NULL",
                (str(order["slate_id"]),),
            ).fetchone()

        details = tuple(
            RecycledExposureDetail(
                impression_id=int(row["impression_id"]),
                slate_id=str(row["slate_id"]),
                user_id=str(row["user_id"]),
                author_id=str(row["author_id"]),
                topic_id=str(row["topic_id"]),
                item_id=str(row["item_id"]),
                slot_index=int(row["slot_index"]),
                served_ts=float(row["served_ts"]),
                is_cold_creator=bool(row["is_cold_creator"]),
            )
            for row in ledger_rows
        )
        requested = tuple(json.loads(str(order["requested_item_ids"])))
        return ExposureRecycleResult(
            recycle_id=str(order["recycle_id"]),
            slate_id=str(order["slate_id"]),
            user_id=str(order["user_id"]),
            scope_mode=str(order["scope_mode"]),
            status=str(order["status"]),
            idempotent_replay=idempotent_replay,
            requested_item_ids=requested,
            recycled_exposure_count=int(order["recycled_exposure_count"]),
            cold_quota_released_count=int(order["cold_quota_released_count"]),
            remaining_effective_exposure_count=int(remaining_row["c"]),
            scope_rule=str(order["scope_rule"]),
            scope_note=str(order["scope_note"]),
            recycled_exposures=details,
            created_ts=float(order["created_ts"]),
            applied_ts=float(order["applied_ts"]),
        )

    def list_recycle_orders(self, *, slate_id: str | None = None, limit: int = 20) -> list[ExposureRecycleResult]:
        safe_limit = max(1, min(200, int(limit)))
        with self.db.connect() as conn:
            if slate_id:
                rows = conn.execute(
                    "SELECT recycle_id FROM exposure_recycle_orders WHERE slate_id = ? "
                    "ORDER BY created_ts ASC, recycle_id ASC LIMIT ?",
                    (slate_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT recycle_id FROM exposure_recycle_orders "
                    "ORDER BY created_ts ASC, recycle_id ASC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [self.get_recycle_order(str(row["recycle_id"])) for row in rows]
