"""M4: SQLite WAL rolling-window author and topic frequency capper."""

from __future__ import annotations

from .contracts import (
    AuthorCapConfig,
    CapDecision,
    ExposureRecord,
    SpacingViolation,
    WindowExposureSnapshot,
)
from .service import AuthorWindowCapService

__all__ = [
    "AuthorCapConfig",
    "AuthorWindowCapService",
    "CapDecision",
    "ExposureRecord",
    "SpacingViolation",
    "WindowExposureSnapshot",
]
