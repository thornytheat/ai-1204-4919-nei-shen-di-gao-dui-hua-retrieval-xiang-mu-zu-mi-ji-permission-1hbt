"""Public service facade for persisting verified compliance reports and atomic JSON exports."""

from __future__ import annotations

from pathlib import Path

from audit_rag_vault.citation_span_verifier.contracts import VerificationReport
from audit_rag_vault.core import VaultWalDB, compute_stable_digest
from audit_rag_vault.dual_evidence_retriever.contracts import RetrievalResponse
from audit_rag_vault.followup_intent_tracker.contracts import RewriteResult
from audit_rag_vault.version_pin import PinFreshnessReport, VersionPin

from .compliance_ledger import ComplianceLedgerStore, evaluate_zero_leakage
from .contracts import (
    ComplianceJournalEntry,
    JournalExportResult,
    JournalSummaryMetrics,
)


class AuditRagJournalService:
    """Records cross-module ACL/revision pruning and grounded citation reports into SQLite WAL."""

    def __init__(self, db: VaultWalDB) -> None:
        self._store = ComplianceLedgerStore(db)

    def record_interaction(
        self,
        session_id: str,
        rewrite: RewriteResult,
        retrieval: RetrievalResponse,
        verification: VerificationReport,
        enforce_zero_leakage: bool = True,
        version_pin: VersionPin | None = None,
        pin_freshness: PinFreshnessReport | None = None,
    ) -> ComplianceJournalEntry:
        """Assemble, verify zero-leakage invariants, and persist a compliance journal entry.

        When a :class:`VersionPin` is supplied the ledger payload records the exact revision-chain
        and authorization snapshot shared by retrieval and verification, plus the commit-time
        freshness report, so every ledger row is traceable to one pinned version.
        """
        hit_revs = [hit.revision_id for hit in retrieval.hits]
        leakage = evaluate_zero_leakage(
            cited_revision_ids=verification.cited_revision_ids,
            returned_hit_revision_ids=hit_revs,
            blocked_revision_ids=retrieval.blocked_revision_ids,
            pruned_revision_ids=retrieval.pruned_revision_ids,
        )
        entry_seed = {
            "session_id": session_id,
            "auditor_id": retrieval.auditor_id,
            "query_ts": retrieval.query_ts,
            "original_query": rewrite.original_utterance,
            "rewritten_query": rewrite.rewritten_query,
            "acl_digest": retrieval.acl_digest,
            "lineage_digest": retrieval.lineage_digest,
            "turn_count": rewrite.updated_state.turn_count,
        }
        entry_id = f"JRN-{compute_stable_digest(entry_seed)[:14].upper()}"
        report_payload = {
            "rewrite": rewrite.to_dict(),
            "retrieval": retrieval.to_dict(),
            "verification": verification.to_dict(),
        }
        if version_pin is not None:
            report_payload["version_pin"] = version_pin.to_dict()
            if pin_freshness is not None:
                report_payload["pin_freshness"] = pin_freshness.to_dict()
        entry = ComplianceJournalEntry(
            entry_id=entry_id,
            session_id=session_id,
            auditor_id=retrieval.auditor_id,
            engagement_id=retrieval.engagement_id,
            query_ts=retrieval.query_ts,
            original_query=rewrite.original_utterance,
            rewritten_query=rewrite.rewritten_query,
            acl_digest=retrieval.acl_digest,
            lineage_digest=retrieval.lineage_digest,
            cache_hit=retrieval.cache_hit,
            blocked_unauthorized_count=retrieval.blocked_unauthorized_count,
            pruned_inactive_revision_count=retrieval.pruned_inactive_revision_count,
            abstained=verification.abstained,
            abstention_code=verification.abstention_code,
            overall_calibrated_prob=verification.overall_calibrated_prob,
            cited_revision_ids=verification.cited_revision_ids,
            leakage_check=leakage,
            report_payload=report_payload,
        )
        return self._store.append_entry(entry, enforce_zero_leakage=enforce_zero_leakage)

    def list_entries(
        self,
        session_id: str | None = None,
        auditor_id: str | None = None,
        limit: int = 100,
    ) -> list[ComplianceJournalEntry]:
        return self._store.list_entries(session_id=session_id, auditor_id=auditor_id, limit=limit)

    def summarize(self) -> JournalSummaryMetrics:
        return self._store.summarize()

    def export_json(self, export_path: str | Path) -> JournalExportResult:
        return self._store.export_atomic_json(export_path)
