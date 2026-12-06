"""Data contracts for workpaper revision lineage, effective windows, and cache fingerprints."""

from __future__ import annotations

import dataclasses
from typing import Any

VALID_REVISION_STATUSES = frozenset({"DRAFT", "ACTIVE", "SUPERSEDED", "REVOKED"})


@dataclasses.dataclass(frozen=True)
class WorkpaperRevisionRecord:
    """Versioned workpaper revision persisted in SQLite WAL with half-open effective window."""

    revision_id: str
    workpaper_id: str
    engagement_id: str
    title: str
    clearance_level: str
    status: str
    supersedes_id: str | None
    effective_start: str
    effective_end: str
    content: str
    historical_exposure_rank: int = 1

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CycleCheckReport:
    """Result of DFS cycle detection on the revision supersedes graph."""

    has_cycle: bool
    cycle_paths: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_cycle": self.has_cycle,
            "cycle_paths": [list(path) for path in self.cycle_paths],
        }


@dataclasses.dataclass(frozen=True)
class EffectiveOverlapConflict:
    """Detected overlap between two active half-open [effective_start, effective_end) windows."""

    workpaper_id: str
    revision_a: str
    revision_b: str
    overlap_start: str
    overlap_end: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CacheFingerprint:
    """Composite version fingerprint combining code version, policy hash, and revision lineage."""

    code_version: str
    policy_digest: str
    lineage_digest: str
    composite_key: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class RevisionFilterResult:
    """Active versus excluded (superseded/revoked/out-of-window) revision split at query_ts."""

    query_ts: str
    lineage_digest: str
    active_revision_ids: tuple[str, ...]
    excluded_reasons: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_ts": self.query_ts,
            "lineage_digest": self.lineage_digest,
            "active_revision_ids": list(self.active_revision_ids),
            "excluded_reasons": dict(self.excluded_reasons),
        }
