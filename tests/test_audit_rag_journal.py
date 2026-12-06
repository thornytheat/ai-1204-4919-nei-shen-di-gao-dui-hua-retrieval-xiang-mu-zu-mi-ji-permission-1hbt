"""Dedicated unit tests for M7 audit_rag_journal."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from audit_rag_vault.audit_rag_journal.service import AuditRagJournalService
from audit_rag_vault.citation_span_verifier.contracts import VerificationReport
from audit_rag_vault.core import AuditVaultError, VaultWalDB
from audit_rag_vault.dual_evidence_retriever.contracts import (
    ChannelScoreDetail,
    RetrievalHit,
    RetrievalResponse,
)
from audit_rag_vault.followup_intent_tracker.contracts import RewriteResult, TrackerState


class TestAuditRagJournal(unittest.TestCase):
    def setUp(self) -> None:
        self.db = VaultWalDB(":memory:")
        self.service = AuditRagJournalService(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def _sample_artifacts(
        self,
        *,
        cited: tuple[str, ...] = ("REV-AR-V2",),
        hit_rev: str = "REV-AR-V2",
        blocked: tuple[str, ...] = ("REV-CORE-V1",),
        pruned: tuple[str, ...] = ("REV-AR-V1",),
        abstained: bool = False,
        abstain_code: str | None = None,
        turn_count: int = 1,
    ):
        rewrite = RewriteResult(
            original_utterance="核查 1122.01-RMB",
            rewritten_query="1122.01-RMB 应收账款",
            coreference_resolved=False,
            bio_tag_sequence=("O", "B-SUBJ"),
            slots=(),
            candidates=(),
            updated_state=TrackerState(session_id="SES-J1", turn_count=turn_count),
        )
        hit = RetrievalHit(
            chunk_id=f"{hit_rev}#C00",
            revision_id=hit_rev,
            workpaper_id="WP-AR",
            engagement_id="ENG-2026-FIN-01",
            title="底稿",
            clearance_level="INTERNAL",
            char_start=0,
            char_end=12,
            raw_text="1122.01-RMB",
            subject_codes=("1122.01-rmb",),
            scores=ChannelScoreDetail(3.0, 1, 0.8, 1, 0.016, 1.0, 0.016),
        )
        retrieval = RetrievalResponse(
            query_text=rewrite.rewritten_query,
            auditor_id="auditor_lin",
            engagement_id="ENG-2026-FIN-01",
            query_ts="2026-08-15T10:30:00Z",
            cache_key="ck-1",
            cache_hit=(turn_count > 1),
            acl_digest="acl-d",
            lineage_digest="lin-d",
            eligible_chunk_count=1,
            blocked_unauthorized_count=len(blocked),
            pruned_inactive_revision_count=len(pruned),
            blocked_revision_ids=blocked,
            pruned_revision_ids=pruned,
            hits=(hit,) if not abstained else (),
        )
        verification = VerificationReport(
            abstained=abstained,
            abstention_code=abstain_code,
            abstention_message="拒答" if abstained else None,
            temperature=1.85,
            ood_energy=-1.4,
            overall_calibrated_prob=0.15 if abstained else 0.84,
            sentences=(),
            cited_revision_ids=cited if not abstained else (),
            unauthorized_citation_attempts=0,
            inactive_citation_attempts=0,
        )
        return rewrite, retrieval, verification

    def test_record_clean_grounded_interaction_passes_zero_leakage(self) -> None:
        rw, ret, ver = self._sample_artifacts()
        entry = self.service.record_interaction("SES-J1", rw, ret, ver)
        self.assertTrue(entry.leakage_check.passed)
        self.assertEqual(entry.cited_revision_ids, ("REV-AR-V2",))
        self.assertEqual(entry.blocked_unauthorized_count, 1)
        self.assertEqual(entry.pruned_inactive_revision_count, 1)

    def test_leakage_of_blocked_unauthorized_revision_raises_compliance_error(self) -> None:
        rw, ret, ver = self._sample_artifacts(
            cited=("REV-CORE-V1",), hit_rev="REV-CORE-V1", blocked=("REV-CORE-V1",)
        )
        with self.assertRaises(AuditVaultError) as ctx:
            self.service.record_interaction("SES-LEAK", rw, ret, ver, enforce_zero_leakage=True)
        self.assertEqual(ctx.exception.code, "COMPLIANCE_LEAKAGE_VIOLATION")

    def test_leakage_of_superseded_revision_raises_compliance_error(self) -> None:
        rw, ret, ver = self._sample_artifacts(
            cited=("REV-AR-V1",), hit_rev="REV-AR-V1", pruned=("REV-AR-V1",)
        )
        with self.assertRaises(AuditVaultError) as ctx:
            self.service.record_interaction("SES-SUP-LEAK", rw, ret, ver, enforce_zero_leakage=True)
        self.assertEqual(ctx.exception.code, "COMPLIANCE_LEAKAGE_VIOLATION")

    def test_summarize_aggregates_grounded_abstained_blocks_and_cache_hits(self) -> None:
        rw1, ret1, ver1 = self._sample_artifacts(turn_count=1)
        rw2, ret2, ver2 = self._sample_artifacts(
            abstained=True, abstain_code="ABSTAIN_UNAUTHORIZED", turn_count=2
        )
        self.service.record_interaction("SES-J1", rw1, ret1, ver1)
        self.service.record_interaction("SES-J1", rw2, ret2, ver2)
        summary = self.service.summarize()
        self.assertEqual(summary.total_queries, 2)
        self.assertEqual(summary.grounded_answers, 1)
        self.assertEqual(summary.abstained_queries, 1)
        self.assertEqual(summary.total_unauthorized_blocks, 2)
        self.assertEqual(summary.zero_leakage_violations, 0)
        self.assertEqual(summary.cache_hits, 1)

    def test_atomic_json_export_writes_valid_digest_and_clean_directory(self) -> None:
        rw, ret, ver = self._sample_artifacts()
        self.service.record_interaction("SES-EXP", rw, ret, ver)
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "ledger" / "audit_journal.json"
            result = self.service.export_json(target)
            self.assertTrue(target.is_file())
            self.assertEqual(result.entry_count, 1)
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(payload["snapshot_digest"], result.snapshot_digest)
            self.assertEqual(len(payload["entries"]), 1)
            # Confirm no lingering temporary files from atomic write
            leftover = [p.name for p in target.parent.iterdir() if p.name.startswith(".vault_tmp_")]
            self.assertEqual(leftover, [])

    def test_filter_entries_by_session_and_auditor(self) -> None:
        rw1, ret1, ver1 = self._sample_artifacts(turn_count=1)
        rw2, ret2, ver2 = self._sample_artifacts(turn_count=2)
        self.service.record_interaction("SES-ALPHA", rw1, ret1, ver1)
        self.service.record_interaction("SES-BETA", rw2, ret2, ver2)
        alpha = self.service.list_entries(session_id="SES-ALPHA")
        self.assertEqual(len(alpha), 1)
        self.assertEqual(alpha[0].session_id, "SES-ALPHA")
        by_auditor = self.service.list_entries(auditor_id="auditor_lin")
        self.assertEqual(len(by_auditor), 2)


if __name__ == "__main__":
    unittest.main()
