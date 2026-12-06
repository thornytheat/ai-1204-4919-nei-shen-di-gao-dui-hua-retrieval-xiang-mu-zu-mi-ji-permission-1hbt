"""SQLite WAL compliance ledger, zero-leakage invariant verifier, and atomic JSON snapshot exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from audit_rag_vault.core import (
    AuditVaultError,
    VaultWalDB,
    atomic_write_json,
    compute_stable_digest,
)

from .contracts import (
    ComplianceJournalEntry,
    JournalExportResult,
    JournalSummaryMetrics,
    LeakageInvariantCheck,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS audit_rag_journal (
    entry_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    auditor_id TEXT NOT NULL,
    engagement_id TEXT NOT NULL,
    query_ts TEXT NOT NULL,
    original_query TEXT NOT NULL,
    rewritten_query TEXT NOT NULL,
    acl_digest TEXT NOT NULL,
    lineage_digest TEXT NOT NULL,
    cache_hit INTEGER NOT NULL,
    blocked_unauthorized_count INTEGER NOT NULL,
    pruned_inactive_revision_count INTEGER NOT NULL,
    abstained INTEGER NOT NULL,
    abstention_code TEXT,
    overall_calibrated_prob REAL NOT NULL,
    cited_revisions_json TEXT NOT NULL,
    leakage_passed INTEGER NOT NULL,
    leakage_json TEXT NOT NULL,
    report_payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_journal_session
    ON audit_rag_journal (session_id, query_ts);
"""


def evaluate_zero_leakage(
    cited_revision_ids: Sequence[str],
    returned_hit_revision_ids: Sequence[str],
    blocked_revision_ids: Sequence[str],
    pruned_revision_ids: Sequence[str],
) -> LeakageInvariantCheck:
    """Verify strictly zero unauthorized or superseded/revoked revisions leaked into hits or citations."""
    exposed = set(cited_revision_ids) | set(returned_hit_revision_ids)
    leaked_unauth = tuple(sorted(exposed & set(blocked_revision_ids)))
    leaked_inactive = tuple(sorted(exposed & set(pruned_revision_ids)))
    passed = (len(leaked_unauth) == 0) and (len(leaked_inactive) == 0)
    digest = compute_stable_digest(
        {
            "passed": passed,
            "leaked_unauthorized": list(leaked_unauth),
            "leaked_inactive": list(leaked_inactive),
            "exposed": sorted(exposed),
        }
    )
    return LeakageInvariantCheck(
        passed=passed,
        leaked_unauthorized_revisions=leaked_unauth,
        leaked_inactive_revisions=leaked_inactive,
        invariant_digest=digest,
    )


class ComplianceLedgerStore:
    """SQLite WAL store for verified internal audit RAG query reports and compliance snapshots."""

    def __init__(self, db: VaultWalDB) -> None:
        self.db = db
        with self.db.connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def append_entry(self, entry: ComplianceJournalEntry, enforce_zero_leakage: bool = True) -> ComplianceJournalEntry:
        if enforce_zero_leakage and not entry.leakage_check.passed:
            raise AuditVaultError(
                "COMPLIANCE_LEAKAGE_VIOLATION",
                "Refusing to commit journal entry with unauthorized or inactive revision leakage",
                entry.leakage_check.to_dict(),
            )
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_rag_journal (
                    entry_id, session_id, auditor_id, engagement_id, query_ts,
                    original_query, rewritten_query, acl_digest, lineage_digest,
                    cache_hit, blocked_unauthorized_count, pruned_inactive_revision_count,
                    abstained, abstention_code, overall_calibrated_prob,
                    cited_revisions_json, leakage_passed, leakage_json, report_payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entry_id) DO UPDATE SET
                    report_payload_json=excluded.report_payload_json,
                    leakage_passed=excluded.leakage_passed,
                    leakage_json=excluded.leakage_json
                """,
                (
                    entry.entry_id,
                    entry.session_id,
                    entry.auditor_id,
                    entry.engagement_id,
                    entry.query_ts,
                    entry.original_query,
                    entry.rewritten_query,
                    entry.acl_digest,
                    entry.lineage_digest,
                    1 if entry.cache_hit else 0,
                    int(entry.blocked_unauthorized_count),
                    int(entry.pruned_inactive_revision_count),
                    1 if entry.abstained else 0,
                    entry.abstention_code,
                    float(entry.overall_calibrated_prob),
                    json.dumps(list(entry.cited_revision_ids), ensure_ascii=False),
                    1 if entry.leakage_check.passed else 0,
                    json.dumps(entry.leakage_check.to_dict(), ensure_ascii=False),
                    json.dumps(entry.report_payload, ensure_ascii=False),
                ),
            )
        return entry

    def list_entries(
        self,
        session_id: str | None = None,
        auditor_id: str | None = None,
        limit: int = 100,
    ) -> list[ComplianceJournalEntry]:
        clauses: list[str] = []
        params: list[object] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if auditor_id is not None:
            clauses.append("auditor_id = ?")
            params.append(auditor_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT * FROM audit_rag_journal "
            f"{where} ORDER BY rowid ASC LIMIT ?"
        )
        params.append(max(1, int(limit)))
        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        result: list[ComplianceJournalEntry] = []
        for row in rows:
            leak_raw = json.loads(str(row["leakage_json"]))
            leak_obj = LeakageInvariantCheck(
                passed=bool(leak_raw["passed"]),
                leaked_unauthorized_revisions=tuple(leak_raw["leaked_unauthorized_revisions"]),
                leaked_inactive_revisions=tuple(leak_raw["leaked_inactive_revisions"]),
                invariant_digest=str(leak_raw["invariant_digest"]),
            )
            result.append(
                ComplianceJournalEntry(
                    entry_id=str(row["entry_id"]),
                    session_id=str(row["session_id"]),
                    auditor_id=str(row["auditor_id"]),
                    engagement_id=str(row["engagement_id"]),
                    query_ts=str(row["query_ts"]),
                    original_query=str(row["original_query"]),
                    rewritten_query=str(row["rewritten_query"]),
                    acl_digest=str(row["acl_digest"]),
                    lineage_digest=str(row["lineage_digest"]),
                    cache_hit=bool(row["cache_hit"]),
                    blocked_unauthorized_count=int(row["blocked_unauthorized_count"]),
                    pruned_inactive_revision_count=int(row["pruned_inactive_revision_count"]),
                    abstained=bool(row["abstained"]),
                    abstention_code=row["abstention_code"],
                    overall_calibrated_prob=float(row["overall_calibrated_prob"]),
                    cited_revision_ids=tuple(json.loads(str(row["cited_revisions_json"]))),
                    leakage_check=leak_obj,
                    report_payload=json.loads(str(row["report_payload_json"])),
                )
            )
        return result

    def summarize(self) -> JournalSummaryMetrics:
        entries = self.list_entries(limit=10000)
        total = len(entries)
        abstained = sum(1 for e in entries if e.abstained)
        grounded = total - abstained
        unauth_blocks = sum(e.blocked_unauthorized_count for e in entries)
        inactive_prunes = sum(e.pruned_inactive_revision_count for e in entries)
        violations = sum(1 for e in entries if not e.leakage_check.passed)
        cache_hits = sum(1 for e in entries if e.cache_hit)
        conflict_escalations = sum(
            1
            for e in entries
            if e.abstention_code == "ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT"
            or (
                (e.report_payload.get("verification") or {}).get("adjudication") or {}
            ).get("decision")
            == "CONFLICT_ESCALATED"
        )
        return JournalSummaryMetrics(
            total_queries=total,
            grounded_answers=grounded,
            abstained_queries=abstained,
            total_unauthorized_blocks=unauth_blocks,
            total_inactive_prunes=inactive_prunes,
            zero_leakage_violations=violations,
            cache_hits=cache_hits,
            conflict_escalations=conflict_escalations,
        )

    def export_atomic_json(self, export_path: str | Path) -> JournalExportResult:
        entries = self.list_entries(limit=10000)
        summary = self.summarize()
        payload = {
            "summary": summary.to_dict(),
            "entries": [entry.to_dict() for entry in entries],
        }
        snapshot_digest = compute_stable_digest(payload)
        payload["snapshot_digest"] = snapshot_digest
        dest = atomic_write_json(export_path, payload)
        return JournalExportResult(
            export_path=str(dest),
            entry_count=len(entries),
            snapshot_digest=snapshot_digest,
            summary=summary,
        )
