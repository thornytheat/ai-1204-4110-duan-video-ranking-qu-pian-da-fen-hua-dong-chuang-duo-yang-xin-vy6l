"""SQLite WAL storage engine, atomic JSON snapshots, config loader, and errors."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import json
import os
import sqlite3
import tempfile
from typing import Any, Iterator


class ArbiterError(Exception):
    """Base exception for feed diversity arbiter domain failures."""

    error_code: str = "ARBITER_ERROR"
    http_status: int = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        return {
            "error": self.error_code,
            "message": self.message,
            "details": self.details,
        }


class FeedValidationError(ArbiterError):
    """Raised when candidate inputs, timestamps, or request payloads are invalid."""

    error_code = "FEED_VALIDATION_ERROR"
    http_status = 400


class ClockWindowError(ArbiterError):
    """Raised when viral topic lifecycle window bounds are invalid."""

    error_code = "CLOCK_WINDOW_ERROR"
    http_status = 422


class QuotaAllocationError(ArbiterError):
    """Raised when cold-start creator slot conservation constraints fail."""

    error_code = "QUOTA_ALLOCATION_ERROR"
    http_status = 422


class PersistenceConflictError(ArbiterError):
    """Raised when SQLite WAL storage operations encounter a conflict."""

    error_code = "PERSISTENCE_CONFLICT"
    http_status = 409


class SlateNotFoundError(ArbiterError):
    """Raised when a recycle request targets a slate_id absent from history."""

    error_code = "SLATE_NOT_FOUND"
    http_status = 404


class RecycleOrderNotFoundError(ArbiterError):
    """Raised when a recycle order id has never been registered."""

    error_code = "RECYCLE_ORDER_NOT_FOUND"
    http_status = 404


class RecycleTargetNotFoundError(ArbiterError):
    """Raised when targeted item_ids cannot be resolved to slate exposures."""

    error_code = "RECYCLE_TARGET_NOT_FOUND"
    http_status = 404


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS viral_topics (
    topic_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    publish_ts REAL NOT NULL,
    expire_ts REAL NOT NULL,
    half_life_sec REAL NOT NULL,
    peak_boost REAL NOT NULL,
    heat_velocity REAL NOT NULL DEFAULT 0.0,
    updated_ts REAL NOT NULL,
    CHECK (expire_ts > publish_ts),
    CHECK (half_life_sec > 0.0)
);

CREATE TABLE IF NOT EXISTS author_impressions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    author_id TEXT NOT NULL,
    topic_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    slot_index INTEGER NOT NULL,
    served_ts REAL NOT NULL,
    slate_id TEXT,
    recycle_id TEXT,
    recycled_ts REAL
);

CREATE INDEX IF NOT EXISTS idx_author_impressions_user_ts
    ON author_impressions (user_id, served_ts);

CREATE INDEX IF NOT EXISTS idx_author_impressions_user_author
    ON author_impressions (user_id, author_id, served_ts);

CREATE TABLE IF NOT EXISTS creator_quota_ledger (
    creator_id TEXT NOT NULL,
    tier TEXT NOT NULL,
    user_segment TEXT NOT NULL,
    allocated_slots INTEGER NOT NULL DEFAULT 0,
    consumed_slots INTEGER NOT NULL DEFAULT 0,
    last_grant_ts REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (creator_id, user_segment)
);

CREATE TABLE IF NOT EXISTS feed_slates (
    slate_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    user_segment TEXT NOT NULL,
    request_ts REAL NOT NULL,
    slot_count INTEGER NOT NULL,
    gini_category REAL NOT NULL,
    ilad_score REAL NOT NULL,
    ndcg_at_k REAL NOT NULL,
    metric_status TEXT NOT NULL,
    cold_slots_granted INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_ts REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_feed_slates_user_ts
    ON feed_slates (user_id, request_ts DESC);

CREATE TABLE IF NOT EXISTS slate_items (
    slate_id TEXT NOT NULL,
    rank_pos INTEGER NOT NULL,
    item_id TEXT NOT NULL,
    author_id TEXT NOT NULL,
    primary_category TEXT NOT NULL,
    topic_id TEXT NOT NULL,
    debiased_score REAL NOT NULL,
    multi_obj_score REAL NOT NULL,
    decay_multiplier REAL NOT NULL,
    final_score REAL NOT NULL,
    is_cold_creator INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (slate_id, rank_pos),
    FOREIGN KEY (slate_id) REFERENCES feed_slates (slate_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS exposure_recycle_orders (
    recycle_id TEXT PRIMARY KEY,
    slate_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    scope_mode TEXT NOT NULL CHECK (scope_mode IN ('full_slate', 'targeted_items')),
    requested_item_ids TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('applied', 'no_effective_exposures')),
    recycled_exposure_count INTEGER NOT NULL,
    cold_quota_released_count INTEGER NOT NULL,
    scope_rule TEXT NOT NULL,
    scope_note TEXT NOT NULL,
    created_ts REAL NOT NULL,
    applied_ts REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_exposure_recycle_orders_slate
    ON exposure_recycle_orders (slate_id, created_ts);

CREATE TABLE IF NOT EXISTS exposure_recycle_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recycle_id TEXT NOT NULL,
    slate_id TEXT NOT NULL,
    impression_id INTEGER NOT NULL UNIQUE,
    user_id TEXT NOT NULL,
    author_id TEXT NOT NULL,
    topic_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    slot_index INTEGER NOT NULL,
    served_ts REAL NOT NULL,
    is_cold_creator INTEGER NOT NULL DEFAULT 0,
    created_ts REAL NOT NULL,
    FOREIGN KEY (recycle_id) REFERENCES exposure_recycle_orders (recycle_id)
);

CREATE INDEX IF NOT EXISTS idx_exposure_recycle_ledger_recycle
    ON exposure_recycle_ledger (recycle_id);
"""


class SlateDatabase:
    """SQLite WAL connection manager shared across stateful arbiter modules."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _initialize_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(SCHEMA_SQL)
            self._migrate_author_impressions(conn)

    @staticmethod
    def _migrate_author_impressions(conn: sqlite3.Connection) -> None:
        """Idempotently add M8 recycle markers to legacy author_impressions tables."""
        existing = {str(row["name"]) for row in conn.execute("PRAGMA table_info(author_impressions);")}
        if "slate_id" not in existing:
            conn.execute("ALTER TABLE author_impressions ADD COLUMN slate_id TEXT;")
        if "recycle_id" not in existing:
            conn.execute("ALTER TABLE author_impressions ADD COLUMN recycle_id TEXT;")
        if "recycled_ts" not in existing:
            conn.execute("ALTER TABLE author_impressions ADD COLUMN recycled_ts REAL;")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_author_impressions_slate ON author_impressions (slate_id);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_author_impressions_recycle "
            "ON author_impressions (recycle_id) WHERE recycle_id IS NOT NULL;"
        )

    def journal_mode(self) -> str:
        with self.connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = self._open_connection()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._open_connection()
        try:
            yield conn
            conn.commit()
        except sqlite3.IntegrityError as exc:
            conn.rollback()
            raise PersistenceConflictError(
                f"SQLite integrity conflict: {exc}",
                details={"db_path": str(self.db_path)},
            ) from exc
        except sqlite3.OperationalError as exc:
            conn.rollback()
            raise PersistenceConflictError(
                f"SQLite operational error: {exc}",
                details={"db_path": str(self.db_path)},
            ) from exc
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def write_atomic_json(target_path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a JSON document atomically via temp file + os.replace."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def default_config_path() -> Path:
    """Resolve default rerank config path relative to repository layout."""
    env_path = os.environ.get("ARBITER_CONFIG_PATH")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[3] / "configs" / "feed_rerank.json"


def load_rerank_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the JSON reranking configuration."""
    cfg_path = Path(path) if path is not None else default_config_path()
    if not cfg_path.is_file():
        raise FeedValidationError(
            f"Configuration file not found: {cfg_path}",
            details={"config_path": str(cfg_path)},
        )
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FeedValidationError(
            f"Invalid JSON in configuration file: {exc}",
            details={"config_path": str(cfg_path)},
        ) from exc
    if not isinstance(raw, dict):
        raise FeedValidationError("Configuration root must be a JSON object")
    required_sections = (
        "slate_size",
        "ips_debias",
        "ctr_watchtime",
        "viral_decay",
        "author_window_cap",
        "category_mmr",
        "cold_creator_boost",
    )
    missing = [key for key in required_sections if key not in raw]
    if missing:
        raise FeedValidationError(
            f"Configuration missing required sections: {', '.join(missing)}",
            details={"missing": missing},
        )
    return raw
