"""Data contracts for project-team clearance tiers, half-open grants, and ACL pre-filtering."""

from __future__ import annotations

import dataclasses
from typing import Any

CLEARANCE_RANKS: dict[str, int] = {
    "PUBLIC": 0,
    "INTERNAL": 1,
    "CONFIDENTIAL": 2,
    "CORE_WORKPAPER": 3,
}


def clearance_rank(level: str) -> int:
    normalized = level.strip().upper()
    if normalized not in CLEARANCE_RANKS:
        raise ValueError(f"Unknown clearance level: {level}")
    return CLEARANCE_RANKS[normalized]


@dataclasses.dataclass(frozen=True)
class ClearanceGrant:
    """Time-bounded project-team clearance grant with half-open [grant_start, grant_end) window."""

    grant_id: str
    auditor_id: str
    role: str
    engagement_id: str
    max_clearance: str
    grant_start: str
    grant_end: str
    revoked: bool = False

    def rank(self) -> int:
        return clearance_rank(self.max_clearance)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ClearanceCandidate:
    """Minimal workpaper descriptor inspected before entering retrieval scoring."""

    revision_id: str
    workpaper_id: str
    engagement_id: str
    clearance_level: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class AclDecision:
    """Authorization decision for one candidate workpaper revision at a specific query timestamp."""

    revision_id: str
    workpaper_id: str
    engagement_id: str
    clearance_level: str
    allowed: bool
    reason_code: str
    matched_grant_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class AclPruneSummary:
    """Pre-retrieval ACL pruning outcome and deterministic ACL state digest."""

    auditor_id: str
    engagement_id: str
    query_ts: str
    acl_digest: str
    active_grant_ids: tuple[str, ...]
    effective_max_clearance: str | None
    allowed_revision_ids: tuple[str, ...]
    denied_decisions: tuple[AclDecision, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "auditor_id": self.auditor_id,
            "engagement_id": self.engagement_id,
            "query_ts": self.query_ts,
            "acl_digest": self.acl_digest,
            "active_grant_ids": list(self.active_grant_ids),
            "effective_max_clearance": self.effective_max_clearance,
            "allowed_revision_ids": list(self.allowed_revision_ids),
            "denied_decisions": [d.to_dict() for d in self.denied_decisions],
        }
