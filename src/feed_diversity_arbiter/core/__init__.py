"""Core persistence, configuration, and domain error primitives."""

from __future__ import annotations

from .slate_store import (
    ArbiterError,
    ClockWindowError,
    FeedValidationError,
    PersistenceConflictError,
    QuotaAllocationError,
    RecycleOrderNotFoundError,
    RecycleTargetNotFoundError,
    SlateDatabase,
    SlateNotFoundError,
    default_config_path,
    load_rerank_config,
    write_atomic_json,
)

__all__ = [
    "ArbiterError",
    "ClockWindowError",
    "FeedValidationError",
    "PersistenceConflictError",
    "QuotaAllocationError",
    "RecycleOrderNotFoundError",
    "RecycleTargetNotFoundError",
    "SlateDatabase",
    "SlateNotFoundError",
    "default_config_path",
    "load_rerank_config",
    "write_atomic_json",
]
