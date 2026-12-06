"""Data contracts for compliance query journal entries, leakage invariants, and atomic exports."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class LeakageInvariantCheck:
    """Zero-leakage compliance check verifying no unauthorized or superseded revision leaked."""

    passed: bool
    leaked_unauthorized_revisions: tuple[str, ...]
    leaked_inactive_revisions: tuple[str, ...]
    invariant_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "leaked_unauthorized_revisions": list(self.leaked_unauthorized_revisions),
            "leaked_inactive_revisions": list(self.leaked_inactive_revisions),
            "invariant_digest": self.invariant_digest,
        }


@dataclasses.dataclass(frozen=True)
class ComplianceJournalEntry:
    """Immutable audit trail record for one conversational RAG query and verification cycle."""

    entry_id: str
    session_id: str
    auditor_id: str
    engagement_id: str
    query_ts: str
    original_query: str
    rewritten_query: str
    acl_digest: str
    lineage_digest: str
    cache_hit: bool
    blocked_unauthorized_count: int
    pruned_inactive_revision_count: int
    abstained: bool
    abstention_code: str | None
    overall_calibrated_prob: float
    cited_revision_ids: tuple[str, ...]
    leakage_check: LeakageInvariantCheck
    report_payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "session_id": self.session_id,
            "auditor_id": self.auditor_id,
            "engagement_id": self.engagement_id,
            "query_ts": self.query_ts,
            "original_query": self.original_query,
            "rewritten_query": self.rewritten_query,
            "acl_digest": self.acl_digest,
            "lineage_digest": self.lineage_digest,
            "cache_hit": self.cache_hit,
            "blocked_unauthorized_count": self.blocked_unauthorized_count,
            "pruned_inactive_revision_count": self.pruned_inactive_revision_count,
            "abstained": self.abstained,
            "abstention_code": self.abstention_code,
            "overall_calibrated_prob": round(self.overall_calibrated_prob, 6),
            "cited_revision_ids": list(self.cited_revision_ids),
            "leakage_check": self.leakage_check.to_dict(),
            "report_payload": self.report_payload,
        }


@dataclasses.dataclass(frozen=True)
class JournalSummaryMetrics:
    """Aggregated compliance telemetry across persisted journal records."""

    total_queries: int
    grounded_answers: int
    abstained_queries: int
    total_unauthorized_blocks: int
    total_inactive_prunes: int
    zero_leakage_violations: int
    cache_hits: int
    conflict_escalations: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class JournalExportResult:
    """Metadata describing an atomically written JSON compliance ledger snapshot."""

    export_path: str
    entry_count: int
    snapshot_digest: str
    summary: JournalSummaryMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_path": self.export_path,
            "entry_count": self.entry_count,
            "snapshot_digest": self.snapshot_digest,
            "summary": self.summary.to_dict(),
        }
