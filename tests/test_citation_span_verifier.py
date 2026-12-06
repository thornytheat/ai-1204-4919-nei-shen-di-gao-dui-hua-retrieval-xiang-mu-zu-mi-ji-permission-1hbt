"""Dedicated unit tests for M6 citation_span_verifier (including )."""

from __future__ import annotations

import unittest

from audit_rag_vault.citation_span_verifier.contracts import VerificationConfig
from audit_rag_vault.citation_span_verifier.grounding_calibrator import (
    compute_expected_calibration_error,
    compute_ood_energy,
    fit_temperature_scaler,
)
from audit_rag_vault.citation_span_verifier.service import CitationSpanVerifierService
from audit_rag_vault.dual_evidence_retriever.contracts import (
    ChannelScoreDetail,
    RetrievalHit,
    RetrievalResponse,
)


class TestCitationSpanVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CitationSpanVerifierService(VerificationConfig())
        self.raw_v2 = (
            "科目代码 1122.01-RMB 函证回函确认余额 ￥1,280,500.00，超期90天应收为 ￥215,000.00。"
            "复核结论：坏账计提比例调整为 12.5%，对应补提金额 ￥26,875.00。"
        )
        self.hit_v2 = RetrievalHit(
            chunk_id="REV-AR-V2#C00",
            revision_id="REV-AR-V2",
            workpaper_id="WP-AR-101",
            engagement_id="ENG-2026-FIN-01",
            title="应收定稿",
            clearance_level="INTERNAL",
            char_start=0,
            char_end=len(self.raw_v2),
            raw_text=self.raw_v2,
            subject_codes=("1122.01-rmb",),
            scores=ChannelScoreDetail(
                lexical_bm25_raw=6.2,
                lexical_rank=1,
                semantic_cosine_raw=0.82,
                semantic_rank=1,
                rrf_base_score=0.016,
                ips_propensity=0.45,
                fused_score=0.018,
            ),
        )

    def _retrieval(
        self,
        query: str,
        hits: tuple[RetrievalHit, ...],
        blocked: tuple[str, ...] = (),
        pruned: tuple[str, ...] = (),
    ) -> RetrievalResponse:
        return RetrievalResponse(
            query_text=query,
            auditor_id="auditor_lin",
            engagement_id="ENG-2026-FIN-01",
            query_ts="2026-08-15T10:30:00Z",
            cache_key="k1",
            cache_hit=False,
            acl_digest="acl1",
            lineage_digest="lin1",
            eligible_chunk_count=len(hits),
            blocked_unauthorized_count=len(blocked),
            pruned_inactive_revision_count=len(pruned),
            blocked_revision_ids=blocked,
            pruned_revision_ids=pruned,
            hits=hits,
        )

    def test_temperature_calibration_significantly_reduces_ece(self) -> None:
        """Temperature scaling reduces Expected Calibration Error (ECE) on overconfident logits."""
        # Overconfident predictions: logits +-4.0 but true positive rate ~75% / ~25%
        logits = [4.2] * 16 + [-4.2] * 16 + [2.8] * 8 + [-2.8] * 8
        labels = [1] * 12 + [0] * 4 + [0] * 12 + [1] * 4 + [1] * 5 + [0] * 3 + [0] * 5 + [1] * 3
        metrics = self.service.calibrate_temperature(logits, labels)
        self.assertGreater(metrics.temperature, 1.5)
        self.assertLess(metrics.calibrated_ece, metrics.raw_ece * 0.5)
        self.assertLess(metrics.calibrated_nll, metrics.raw_nll)
        self.assertGreaterEqual(compute_expected_calibration_error([0.9, 0.1], [1, 0]), 0.0)

    def test_ood_query_triggers_explicit_abstention(self) -> None:
        """Synthetic OOD query with low semantic/lexical support triggers ABSTAIN_OOD_LOW_CONFIDENCE."""
        weak_hit = RetrievalHit(
            chunk_id="REV-AR-V2#C00",
            revision_id="REV-AR-V2",
            workpaper_id="WP-AR-101",
            engagement_id="ENG-2026-FIN-01",
            title="应收定稿",
            clearance_level="INTERNAL",
            char_start=0,
            char_end=len(self.raw_v2),
            raw_text=self.raw_v2,
            subject_codes=("1122.01-rmb",),
            scores=ChannelScoreDetail(0.0, 1, 0.04, 1, 0.01, 1.0, 0.01),
        )
        ret = self._retrieval("火星轨道转移霍曼变轨脉冲燃料计算公式与量子退相干时间", (weak_hit,))
        report = self.service.verify_and_synthesize(
            ret.query_text, ret, {"REV-AR-V2": self.raw_v2}
        )
        self.assertTrue(report.abstained)
        self.assertEqual(report.abstention_code, "ABSTAIN_OOD_LOW_CONFIDENCE")
        self.assertGreater(report.ood_energy, self.service.config.ood_energy_threshold)
        self.assertGreater(compute_ood_energy([-2.0]), compute_ood_energy([3.0]))

    def test_grounded_in_distribution_query_verifies_verbatim_spans(self) -> None:
        ret = self._retrieval("1122.01-RMB 应收账款坏账计提比例与补提金额", (self.hit_v2,))
        report = self.service.verify_and_synthesize(
            ret.query_text, ret, {"REV-AR-V2": self.raw_v2}
        )
        self.assertFalse(report.abstained)
        self.assertEqual(report.cited_revision_ids, ("REV-AR-V2",))
        self.assertGreaterEqual(len(report.sentences), 1)
        for sent in report.sentences:
            self.assertTrue(sent.grounded)
            for cit in sent.citations:
                self.assertTrue(cit.verbatim_verified)
                self.assertEqual(self.raw_v2[cit.char_start : cit.char_end], cit.quoted_raw)

    def test_tampered_numeric_claim_rejected_by_strict_numeric_check(self) -> None:
        ret = self._retrieval("1122.01-RMB 坏账计提比例", (self.hit_v2,))
        tampered = [("科目 1122.01-RMB 坏账计提比例调整为 99.5%，补提金额 ￥999,000.00。", "REV-AR-V2", 0, len(self.raw_v2))]
        report = self.service.verify_and_synthesize(
            ret.query_text, ret, {"REV-AR-V2": self.raw_v2}, candidate_sentences=tampered
        )
        self.assertTrue(report.abstained)
        self.assertEqual(report.abstention_code, "ABSTAIN_UNGROUNDED_CLAIM")
        self.assertEqual(report.sentences[0].reason_code, "NUMERIC_MISMATCH")

    def test_unauthorized_and_superseded_citation_attempts_are_blocked(self) -> None:
        ret = self._retrieval(
            "1122.01-RMB 坏账计提",
            (self.hit_v2,),
            blocked=("REV-CORE-V1",),
            pruned=("REV-AR-V1",),
        )
        bad_unauth = [("关联方票据贴现 ￥18,500,000.00", "REV-CORE-V1", 0, 10)]
        r_unauth = self.service.verify_and_synthesize(
            ret.query_text, ret, {"REV-AR-V2": self.raw_v2}, candidate_sentences=bad_unauth
        )
        self.assertTrue(r_unauth.abstained)
        self.assertEqual(r_unauth.abstention_code, "ABSTAIN_UNAUTHORIZED")
        self.assertEqual(r_unauth.unauthorized_citation_attempts, 1)

        bad_sup = [("初稿建议按 8.0% 计提坏账准备", "REV-AR-V1", 0, 10)]
        r_sup = self.service.verify_and_synthesize(
            ret.query_text, ret, {"REV-AR-V2": self.raw_v2}, candidate_sentences=bad_sup
        )
        self.assertTrue(r_sup.abstained)
        self.assertEqual(r_sup.abstention_code, "ABSTAIN_SUPERSEDED_ONLY")
        self.assertEqual(r_sup.inactive_citation_attempts, 1)

    def test_targeted_subject_code_in_blocked_revision_abstains_unauthorized(self) -> None:
        ret = self._retrieval(
            "查询科目 1002.09-RMB 银行存款资金池关联方票据贴现",
            (self.hit_v2,),
            blocked=("REV-CORE-V1",),
        )
        raw_map = {
            "REV-AR-V2": self.raw_v2,
            "REV-CORE-V1": "科目代码 1002.09-RMB 关联方票据贴现 ￥18,500,000.00",
        }
        report = self.service.verify_and_synthesize(ret.query_text, ret, raw_map)
        self.assertTrue(report.abstained)
        self.assertEqual(report.abstention_code, "ABSTAIN_UNAUTHORIZED")
        self.assertEqual(fit_temperature_scaler([], []).temperature, 1.0)


if __name__ == "__main__":
    unittest.main()
