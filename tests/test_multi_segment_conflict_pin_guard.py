"""Regression tests for the three adjudication hardening requirements:

1. Multi-segment same-subject amount conflict adjudication (M6) — no top-score-only silent drop.
2. Replacement registration rejection for missing / cross-project-group / cross-workpaper targets (M5).
3. Query version pinning across retrieval -> verification -> journal with commit-time drift fence.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from audit_rag_vault.api import AuditVaultRouter, dispatch
from audit_rag_vault.cli import AuditRagVaultEngine, main as cli_main
from audit_rag_vault.citation_span_verifier.contracts import VerificationConfig
from audit_rag_vault.citation_span_verifier.conflict_adjudicator import extract_amount_claims
from audit_rag_vault.citation_span_verifier.service import CitationSpanVerifierService
from audit_rag_vault.core import AuditVaultError
from audit_rag_vault.dual_evidence_retriever.contracts import (
    ChannelScoreDetail,
    RetrievalHit,
    RetrievalResponse,
)
from audit_rag_vault.revision_expiry_chain.contracts import WorkpaperRevisionRecord


def _score() -> ChannelScoreDetail:
    return ChannelScoreDetail(
        lexical_bm25_raw=6.2,
        lexical_rank=1,
        semantic_cosine_raw=0.82,
        semantic_rank=1,
        rrf_base_score=0.016,
        ips_propensity=0.45,
        fused_score=0.018,
    )


def _conflict_text_a(amount: str = "￥860,000.00") -> str:
    return (
        "科目代码 1122.02-RMB（应收账款-华北大区）A组函证回函确认余额 "
        f"{amount}，坏账计提比例 5.0%。"
    )


def _conflict_text_b(amount: str = "￥945,000.00") -> str:
    return (
        "科目代码 1122.02-RMB（应收账款-华北大区）B组复核函证确认余额 "
        f"{amount}，坏账计提比例 5.0%。"
    )


def _hit(revision_id: str, workpaper_id: str, raw_text: str) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=f"{revision_id}#C00",
        revision_id=revision_id,
        workpaper_id=workpaper_id,
        engagement_id="ENG-2026-FIN-01",
        title=f"底稿 {revision_id}",
        clearance_level="INTERNAL",
        char_start=0,
        char_end=len(raw_text),
        raw_text=raw_text,
        subject_codes=("1122.02-rmb",),
        scores=_score(),
    )


def _retrieval(query: str, hits: tuple[RetrievalHit, ...]) -> RetrievalResponse:
    return RetrievalResponse(
        query_text=query,
        auditor_id="auditor_lin",
        engagement_id="ENG-2026-FIN-01",
        query_ts="2026-08-15T10:30:00Z",
        cache_key="k-conflict",
        cache_hit=False,
        acl_digest="acl-conflict",
        lineage_digest="lin-conflict",
        eligible_chunk_count=len(hits),
        blocked_unauthorized_count=0,
        pruned_inactive_revision_count=0,
        blocked_revision_ids=(),
        pruned_revision_ids=(),
        hits=hits,
    )


QUERY = "请核查科目 1122.02-RMB 应收账款华北大区的最新函证确认余额"


class TestMultiSegmentConflictAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CitationSpanVerifierService(VerificationConfig())
        self.raw_a = _conflict_text_a()
        self.raw_b = _conflict_text_b()
        self.hit_a = _hit("REV-AR-102-A1", "WP-AR-102-A", self.raw_a)
        self.hit_b = _hit("REV-AR-102-B1", "WP-AR-102-B", self.raw_b)

    def test_two_valid_segments_with_mismatched_amounts_escalate_with_all_sides(self) -> None:
        ret = _retrieval(QUERY, (self.hit_a, self.hit_b))
        report = self.service.verify_and_synthesize(
            QUERY,
            ret,
            {"REV-AR-102-A1": self.raw_a, "REV-AR-102-B1": self.raw_b},
        )

        self.assertTrue(report.abstained)
        self.assertEqual(report.abstention_code, "ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT")
        adj = report.adjudication
        self.assertIsNotNone(adj)
        assert adj is not None
        self.assertEqual(adj.review_mode, "multi_segment_parallel")
        self.assertEqual(adj.decision, "CONFLICT_ESCALATED")
        self.assertEqual(adj.conflict_count, 1)
        self.assertEqual(adj.scanned_revision_ids, ("REV-AR-102-A1", "REV-AR-102-B1"))

        conflict = adj.conflicts[0]
        self.assertEqual(conflict.subject_code, "1122.02-rmb")
        self.assertEqual(conflict.metric, "confirmed_balance")
        self.assertEqual(conflict.unit, "CNY")
        self.assertEqual(set(conflict.distinct_values), {"860000.00", "945000.00"})
        self.assertEqual(len(conflict.sides), 2)

        # Both conflicting sources are cited verbatim; neither amount is silently dropped.
        self.assertEqual(
            set(report.cited_revision_ids), {"REV-AR-102-A1", "REV-AR-102-B1"}
        )
        side_by_rev = {side.claim.revision_id: side for side in conflict.sides}
        for rev_id, raw in (
            ("REV-AR-102-A1", self.raw_a),
            ("REV-AR-102-B1", self.raw_b),
        ):
            side = side_by_rev[rev_id]
            claim = side.claim
            self.assertTrue(side.grounded)
            self.assertEqual(raw[claim.char_start : claim.char_end], claim.amount_raw)
            self.assertIsNotNone(side.citation)
            assert side.citation is not None
            self.assertTrue(side.citation.verbatim_verified)
            self.assertEqual(raw[side.citation.char_start : side.citation.char_end],
                             side.citation.quoted_raw)
            self.assertIn(claim.amount_raw, report.abstention_message or "")

        # Every verified sentence remains grounded with its own citation.
        self.assertEqual(len(report.sentences), 2)
        for sentence in report.sentences:
            self.assertTrue(sentence.grounded)
            self.assertEqual(len(sentence.citations), 1)

    def test_agreeing_amounts_corroborate_and_answer_without_abstention(self) -> None:
        raw_b_same = _conflict_text_b("￥860,000.00")
        hit_b_same = _hit("REV-AR-102-B1", "WP-AR-102-B", raw_b_same)
        ret = _retrieval(QUERY, (self.hit_a, hit_b_same))
        report = self.service.verify_and_synthesize(
            QUERY,
            ret,
            {"REV-AR-102-A1": self.raw_a, "REV-AR-102-B1": raw_b_same},
        )
        self.assertFalse(report.abstained)
        self.assertIsNone(report.abstention_code)
        adj = report.adjudication
        assert adj is not None
        self.assertEqual(adj.decision, "MULTI_SEGMENT_CORROBORATED")
        self.assertEqual(adj.conflict_count, 0)
        self.assertEqual(
            list(report.cited_revision_ids), ["REV-AR-102-A1", "REV-AR-102-B1"]
        )

    def test_single_segment_keeps_fast_path_and_legacy_citation(self) -> None:
        ret = _retrieval(QUERY, (self.hit_a,))
        report = self.service.verify_and_synthesize(
            QUERY, ret, {"REV-AR-102-A1": self.raw_a}
        )
        self.assertFalse(report.abstained)
        adj = report.adjudication
        assert adj is not None
        self.assertEqual(adj.review_mode, "single_top_segment")
        self.assertEqual(adj.decision, "SINGLE_TOP_SEGMENT_FAST_PATH")
        self.assertEqual(adj.conflict_count, 0)
        self.assertEqual(list(report.cited_revision_ids), ["REV-AR-102-A1"])
        self.assertEqual(len(report.sentences), 1)

    def test_flag_all_policy_retains_answer_but_flags_conflict(self) -> None:
        service = CitationSpanVerifierService(
            VerificationConfig(on_amount_conflict="flag_all")
        )
        ret = _retrieval(QUERY, (self.hit_a, self.hit_b))
        report = service.verify_and_synthesize(
            QUERY,
            ret,
            {"REV-AR-102-A1": self.raw_a, "REV-AR-102-B1": self.raw_b},
        )
        self.assertFalse(report.abstained)
        adj = report.adjudication
        assert adj is not None
        self.assertEqual(adj.decision, "CONFLICT_FLAGGED")
        self.assertEqual(adj.conflict_count, 1)

    def test_never_mode_restores_highest_score_single_segment_entry(self) -> None:
        service = CitationSpanVerifierService(
            VerificationConfig(multi_segment_review="never")
        )
        ret = _retrieval(QUERY, (self.hit_a, self.hit_b))
        report = service.verify_and_synthesize(
            QUERY,
            ret,
            {"REV-AR-102-A1": self.raw_a, "REV-AR-102-B1": self.raw_b},
        )
        self.assertFalse(report.abstained)
        self.assertFalse(report.conflict_detected)
        self.assertEqual(report.conflicts, ())
        adj = report.adjudication
        assert adj is not None
        self.assertEqual(adj.review_mode, "single_top_segment")
        self.assertEqual(adj.decision, "SINGLE_TOP_SEGMENT_FAST_PATH")
        self.assertEqual(adj.conflict_count, 0)
        self.assertEqual(list(report.cited_revision_ids), ["REV-AR-102-A1"])
        self.assertEqual(len(report.sentences), 1)

    def test_candidate_sentence_mode_still_cross_checks_all_code_scoped_hits(self) -> None:
        """Even when caller supplies candidate claims, the entry must not miss a parallel conflict."""
        ret = _retrieval(QUERY, (self.hit_a, self.hit_b))
        candidates = [
            (self.raw_a, "REV-AR-102-A1", 0, len(self.raw_a)),
            (self.raw_b, "REV-AR-102-B1", 0, len(self.raw_b)),
        ]
        report = self.service.verify_and_synthesize(
            QUERY,
            ret,
            {"REV-AR-102-A1": self.raw_a, "REV-AR-102-B1": self.raw_b},
            candidate_sentences=candidates,
        )
        self.assertTrue(report.abstained)
        self.assertEqual(report.abstention_code, "ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT")
        self.assertTrue(report.conflict_detected)
        self.assertEqual(len(report.conflicts), 1)
        self.assertEqual(
            set(report.conflicts[0].distinct_values), {"860000.00", "945000.00"}
        )

    def test_amount_extraction_aligns_metrics_with_clause_bounded_context(self) -> None:
        raw = (
            "科目代码 1122.01-RMB 函证回函确认余额 ￥1,280,500.00，"
            "超期90天应收为 ￥215,000.00。复核结论：坏账计提比例调整为 12.5%，"
            "对应补提金额 ￥26,875.00。"
        )
        claims = extract_amount_claims(
            raw,
            subject_code="1122.01-rmb",
            revision_id="REV-AR-101-V2",
            workpaper_id="WP-AR-101",
            chunk_id="REV-AR-101-V2#C00",
        )
        slots = {(c.metric, c.unit): c.amount_value for c in claims}
        self.assertEqual(slots[("confirmed_balance", "CNY")], 1_280_500.0)
        self.assertEqual(slots[("overdue_balance", "CNY")], 215_000.0)
        self.assertEqual(slots[("bad_debt_provision", "CNY")], 26_875.0)
        self.assertEqual(slots[("provision_ratio", "%")], 12.5)
        # Subject-code digits and bare year-like numbers are not extracted as amounts.
        self.assertNotIn(("stated_amount", "UNKNOWN_CURRENCY"), slots)


class TestSupersedeTargetGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = AuditRagVaultEngine(db_path=":memory:")
        self.service = self.engine.revisions

    def tearDown(self) -> None:
        self.engine.close()

    def _rev(
        self,
        rev_id: str,
        *,
        wp: str = "WP-A",
        eng: str = "ENG-2026-FIN-01",
        sup: str | None = None,
    ) -> WorkpaperRevisionRecord:
        return WorkpaperRevisionRecord(
            revision_id=rev_id,
            workpaper_id=wp,
            engagement_id=eng,
            title=f"底稿 {rev_id}",
            clearance_level="INTERNAL",
            status="ACTIVE",
            supersedes_id=sup,
            effective_start="2026-01-01T00:00:00Z",
            effective_end="2027-01-01T00:00:00Z",
            content=f"content-{rev_id}",
        )

    def test_missing_supersedes_target_is_rejected(self) -> None:
        with self.assertRaises(AuditVaultError) as ctx:
            self.service.register_revision(self._rev("REV-NEW", sup="REV-GHOST"))
        self.assertEqual(ctx.exception.code, "SUPERSEDE_TARGET_NOT_FOUND")
        self.assertFalse(self.service.get_revision("REV-NEW"))

    def test_cross_project_group_replacement_rejected_and_other_group_version_untouched(self) -> None:
        self.service.register_revision(
            self._rev("REV-PROC-1", wp="WP-PROC", eng="ENG-2026-PROC-02")
        )
        target_before = self.service.get_revision("REV-PROC-1")
        assert target_before is not None

        with self.assertRaises(AuditVaultError) as ctx:
            self.service.register_revision(
                self._rev("REV-FIN-INTRUDER", wp="WP-PROC", sup="REV-PROC-1")
            )
        self.assertEqual(ctx.exception.code, "SUPERSEDE_ENGAGEMENT_SCOPE_MISMATCH")

        target_after = self.service.get_revision("REV-PROC-1")
        assert target_after is not None
        self.assertEqual(target_after.status, "ACTIVE")
        self.assertEqual(target_after.effective_end, target_before.effective_end)
        self.assertFalse(self.service.get_revision("REV-FIN-INTRUDER"))

    def test_cross_workpaper_replacement_same_group_rejected(self) -> None:
        self.service.register_revision(self._rev("REV-A-1", wp="WP-A"))
        with self.assertRaises(AuditVaultError) as ctx:
            self.service.register_revision(
                self._rev("REV-A-X", wp="WP-OTHER", sup="REV-A-1")
            )
        self.assertEqual(ctx.exception.code, "SUPERSEDE_WORKPAPER_MISMATCH")
        old = self.service.get_revision("REV-A-1")
        assert old is not None
        self.assertEqual(old.status, "ACTIVE")

    def test_self_reference_still_reports_cycle(self) -> None:
        with self.assertRaises(AuditVaultError) as ctx:
            self.service.register_revision(self._rev("R-LOOP", wp="WP-L", sup="R-LOOP"))
        self.assertEqual(ctx.exception.code, "REVISION_CYCLE_DETECTED")

    def test_http_register_maps_guard_codes_to_status_and_keeps_target(self) -> None:
        self.engine.load_sample_vault()
        router = AuditVaultRouter(self.engine)
        code, resp = dispatch(
            "POST",
            "/api/revisions/register",
            {
                "revision_id": "REV-HTTP-INTRUDER",
                "workpaper_id": "WP-PROC-510",
                "engagement_id": "ENG-2026-FIN-01",
                "title": "越权替代",
                "clearance_level": "CONFIDENTIAL",
                "status": "ACTIVE",
                "supersedes_id": "REV-PROC-510-V1",
                "effective_start": "2026-08-01T00:00:00Z",
                "effective_end": "2027-01-01T00:00:00Z",
                "content": "x",
            },
            router=router,
        )
        self.assertEqual(code, 403)
        self.assertEqual(resp["error"]["code"], "SUPERSEDE_ENGAGEMENT_SCOPE_MISMATCH")
        target = self.engine.revisions.get_revision("REV-PROC-510-V1")
        assert target is not None
        self.assertEqual(target.status, "ACTIVE")

        code, resp = dispatch(
            "POST",
            "/api/revisions/register",
            {
                "revision_id": "REV-HTTP-GHOST",
                "workpaper_id": "WP-X",
                "engagement_id": "ENG-2026-FIN-01",
                "title": "幽灵",
                "clearance_level": "INTERNAL",
                "status": "ACTIVE",
                "supersedes_id": "REV-NOPE",
                "effective_start": "2026-08-01T00:00:00Z",
                "effective_end": "2027-01-01T00:00:00Z",
                "content": "x",
            },
            router=router,
        )
        self.assertEqual(code, 404)
        self.assertEqual(resp["error"]["code"], "SUPERSEDE_TARGET_NOT_FOUND")


class TestQueryVersionPinConsistency(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = AuditRagVaultEngine(db_path=":memory:")
        self.engine.load_sample_vault()
        self.fixture = self.engine.load_multi_segment_conflict_fixture()

    def tearDown(self) -> None:
        self.engine.close()

    def test_conflict_turn_is_pinned_and_ledger_records_same_version(self) -> None:
        res = self.engine.query_turn(
            session_id="PIN-OK",
            auditor_id=self.fixture["auditor_id"],
            engagement_id=self.fixture["engagement_id"],
            query_ts=self.fixture["query_ts"],
            utterance=self.fixture["query"],
        )
        self.assertEqual(res["abstention_code"], "ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT")
        self.assertTrue(res["pin_fresh"])
        pin = res["version_pin"]
        self.assertIn("REV-AR-102-A1", pin["active_revision_ids"])
        self.assertIn("REV-AR-102-B1", pin["active_revision_ids"])

        entries = self.engine.journal.list_entries(session_id="PIN-OK")
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry.lineage_digest, pin["lineage_digest"])
        self.assertEqual(entry.acl_digest, pin["acl_digest"])
        payload_pin = entry.report_payload["version_pin"]
        self.assertEqual(payload_pin["pin_digest"], pin["pin_digest"])
        self.assertTrue(entry.report_payload["pin_freshness"]["fresh"])
        self.assertTrue(entry.leakage_check.passed)
        # The persisted verification payload carries the full conflict ruling.
        verification = entry.report_payload["verification"]
        self.assertEqual(
            verification["abstention_code"], "ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT"
        )
        self.assertEqual(verification["adjudication"]["conflict_count"], 1)

    def test_concurrent_revocation_and_grant_withdrawal_drifts_pin_and_blocks_ledger(self) -> None:
        pin = self.engine.capture_version_pin(
            self.fixture["auditor_id"],
            self.fixture["engagement_id"],
            self.fixture["query_ts"],
        )
        self.assertTrue(self.engine.check_version_pin(pin).fresh)

        # Simulate a concurrent chain revocation + authorization withdrawal after pin capture.
        self.assertTrue(self.engine.revisions.revoke_revision("REV-AR-102-A1"))
        self.assertTrue(self.engine.acl.revoke_grant("GRT-LIN-FIN-02"))

        report = self.engine.check_version_pin(pin)
        self.assertFalse(report.fresh)
        self.assertIn("LINEAGE_DIGEST_CHANGED", report.reasons)
        self.assertIn("ACL_DIGEST_CHANGED", report.reasons)
        self.assertIn("REVISION_NO_LONGER_ACTIVE:REV-AR-102-A1", report.reasons)
        self.assertIn("GRANT_NO_LONGER_ACTIVE:GRT-LIN-FIN-02", report.reasons)

        with self.assertRaises(AuditVaultError) as ctx:
            self.engine.assert_version_pin_fresh(pin)
        self.assertEqual(ctx.exception.code, "QUERY_VERSION_PIN_DRIFT")

        before = len(self.engine.journal.list_entries(limit=10000))
        with self.assertRaises(AuditVaultError) as drift_ctx:
            self.engine.query_turn(
                session_id="PIN-RACE",
                auditor_id=self.fixture["auditor_id"],
                engagement_id=self.fixture["engagement_id"],
                query_ts=self.fixture["query_ts"],
                utterance=self.fixture["query"],
                version_pin=pin,
            )
        self.assertEqual(drift_ctx.exception.code, "QUERY_VERSION_PIN_DRIFT")
        after = len(self.engine.journal.list_entries(limit=10000))
        self.assertEqual(before, after, "drifted inquiry must not append a journal entry")
        self.assertEqual(self.engine.journal.list_entries(session_id="PIN-RACE"), [])

    def test_degraded_run_reports_conflict_and_pin_drift_sections(self) -> None:
        deg = self.engine.run_degraded()
        conflict = deg["multi_segment_amount_conflict"]
        self.assertTrue(conflict["detected"])
        self.assertEqual(
            conflict["abstention_code"], "ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT"
        )
        self.assertEqual(conflict["conflict_count"], 1)
        self.assertEqual(
            set(conflict["cited_revision_ids"]),
            {"REV-AR-102-A1", "REV-AR-102-B1"},
        )
        self.assertTrue(conflict["leakage_passed"])
        self.assertTrue(conflict["pin_fresh"])

        drift = deg["concurrent_version_pin"]
        self.assertTrue(drift["drift_blocked"])
        self.assertEqual(drift["error_code"], "QUERY_VERSION_PIN_DRIFT")
        self.assertTrue(drift["ledger_unchanged"])
        self.assertEqual(drift["journal_entries_before"], drift["journal_entries_after"])

        summary = deg["journal_summary"]
        self.assertEqual(summary["zero_leakage_violations"], 0)
        self.assertGreaterEqual(summary["conflict_escalations"], 1)

    def test_http_query_conflict_end_to_end(self) -> None:
        router = AuditVaultRouter(self.engine)
        code, resp = dispatch(
            "POST",
            "/api/query",
            {
                "session_id": "HTTP-CONFLICT-TEST",
                "auditor_id": self.fixture["auditor_id"],
                "engagement_id": self.fixture["engagement_id"],
                "query_ts": self.fixture["query_ts"],
                "utterance": self.fixture["query"],
            },
            router=router,
        )
        self.assertEqual(code, 200)
        self.assertTrue(resp["abstained"])
        self.assertEqual(resp["abstention_code"], "ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT")
        self.assertTrue(resp["conflict_detected"])
        self.assertEqual(
            set(resp["cited_revision_ids"]), {"REV-AR-102-A1", "REV-AR-102-B1"}
        )
        self.assertTrue(resp["leakage_check"]["passed"])

    def test_cli_conflict_command_exits_zero_and_emits_conflict_verdict(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--db", ":memory:", "conflict"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["mode"], "multi_segment_conflict")
        self.assertEqual(
            parsed["result"]["abstention_code"],
            "ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT",
        )
        self.assertTrue(parsed["result"]["conflict_detected"])


class TestSupersedeRegistrationPersistsAcrossFileDb(unittest.TestCase):
    """File-backed SQLite path: rejected cross-group replacement must leave no trace."""

    def test_rejected_registration_leaves_file_store_intact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "guard.sqlite3"
            engine = AuditRagVaultEngine(db_path=str(db_path))
            try:
                engine.load_sample_vault()
                with self.assertRaises(AuditVaultError) as ctx:
                    engine.revisions.register_revision(
                        WorkpaperRevisionRecord(
                            revision_id="REV-FIN-TRY-REPLACE-PROC",
                            workpaper_id="WP-PROC-510",
                            engagement_id="ENG-2026-FIN-01",
                            title="越权",
                            clearance_level="CONFIDENTIAL",
                            status="ACTIVE",
                            supersedes_id="REV-PROC-510-V1",
                            effective_start="2026-08-01T00:00:00Z",
                            effective_end="2027-01-01T00:00:00Z",
                            content="x",
                        )
                    )
                self.assertEqual(
                    ctx.exception.code, "SUPERSEDE_ENGAGEMENT_SCOPE_MISMATCH"
                )
            finally:
                engine.close()

            reopened = AuditRagVaultEngine(db_path=str(db_path))
            try:
                self.assertIsNone(
                    reopened.revisions.get_revision("REV-FIN-TRY-REPLACE-PROC")
                )
                proc = reopened.revisions.get_revision("REV-PROC-510-V1")
                assert proc is not None
                self.assertEqual(proc.status, "ACTIVE")
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
