"""Dedicated unit tests for M4 dual_evidence_retriever (including  and )."""

from __future__ import annotations

import unittest

from audit_rag_vault.clearance_acl_gate.contracts import ClearanceGrant
from audit_rag_vault.clearance_acl_gate.service import ClearanceAclGateService
from audit_rag_vault.core import VaultWalDB
from audit_rag_vault.dual_evidence_retriever.contracts import RetrievalConfig
from audit_rag_vault.dual_evidence_retriever.rrf_ranker import fuse_rrf_with_ips
from audit_rag_vault.dual_evidence_retriever.service import DualEvidenceRetrieverService
from audit_rag_vault.revision_expiry_chain.contracts import WorkpaperRevisionRecord
from audit_rag_vault.revision_expiry_chain.service import RevisionExpiryChainService
from audit_rag_vault.workpaper_chunk_indexer.contracts import WorkpaperSourceDoc
from audit_rag_vault.workpaper_chunk_indexer.service import WorkpaperChunkIndexerService


class TestDualEvidenceRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.db = VaultWalDB(":memory:")
        self.acl = ClearanceAclGateService(self.db)
        self.revisions = RevisionExpiryChainService(self.db)
        self.indexer = WorkpaperChunkIndexerService()
        self.retriever = DualEvidenceRetrieverService(
            acl_service=self.acl,
            revision_service=self.revisions,
            indexer_service=self.indexer,
            config=RetrievalConfig(top_k=5),
        )
        self.acl.register_grant(
            ClearanceGrant(
                grant_id="G-LIN",
                auditor_id="auditor_lin",
                role="SENIOR_AUDITOR",
                engagement_id="ENG-2026-FIN-01",
                max_clearance="CONFIDENTIAL",
                grant_start="2026-01-01T00:00:00Z",
                grant_end="2027-01-01T00:00:00Z",
            )
        )
        self.revisions.register_revision(
            WorkpaperRevisionRecord(
                revision_id="REV-AR-V1",
                workpaper_id="WP-AR",
                engagement_id="ENG-2026-FIN-01",
                title="应收初稿",
                clearance_level="INTERNAL",
                status="SUPERSEDED",
                supersedes_id=None,
                effective_start="2026-01-01T00:00:00Z",
                effective_end="2026-06-01T00:00:00Z",
                content="科目 1122.01-RMB 应收账款初稿坏账计提比例 8.0%。",
                historical_exposure_rank=1,
            )
        )
        self.revisions.register_revision(
            WorkpaperRevisionRecord(
                revision_id="REV-AR-V2",
                workpaper_id="WP-AR",
                engagement_id="ENG-2026-FIN-01",
                title="应收定稿",
                clearance_level="INTERNAL",
                status="ACTIVE",
                supersedes_id="REV-AR-V1",
                effective_start="2026-06-01T00:00:00Z",
                effective_end="2027-01-01T00:00:00Z",
                content="科目 1122.01-RMB 华东应收账款函证确认余额 ￥1,280,500.00，坏账计提比例 12.5%。",
                historical_exposure_rank=6,
            )
        )
        self.revisions.register_revision(
            WorkpaperRevisionRecord(
                revision_id="REV-AP-V1",
                workpaper_id="WP-AP",
                engagement_id="ENG-2026-FIN-01",
                title="应付暂估",
                clearance_level="CONFIDENTIAL",
                status="ACTIVE",
                supersedes_id=None,
                effective_start="2026-01-01T00:00:00Z",
                effective_end="2027-01-01T00:00:00Z",
                content="科目 2202.04-USD 应付账款海外设备暂估跨期少计负债 ￥640,000.00。",
                historical_exposure_rank=2,
            )
        )
        self.revisions.register_revision(
            WorkpaperRevisionRecord(
                revision_id="REV-CORE-V1",
                workpaper_id="WP-CORE",
                engagement_id="ENG-2026-FIN-01",
                title="核心资金底稿",
                clearance_level="CORE_WORKPAPER",
                status="ACTIVE",
                supersedes_id=None,
                effective_start="2026-01-01T00:00:00Z",
                effective_end="2027-01-01T00:00:00Z",
                content="科目 1002.09-RMB 银行存款资金池关联方票据贴现 ￥18,500,000.00。",
                historical_exposure_rank=1,
            )
        )

    def tearDown(self) -> None:
        self.db.close()

    def _chunks(self):
        docs = [
            WorkpaperSourceDoc(
                revision_id=r.revision_id,
                workpaper_id=r.workpaper_id,
                engagement_id=r.engagement_id,
                title=r.title,
                clearance_level=r.clearance_level,
                content=r.content,
                historical_exposure_rank=r.historical_exposure_rank,
            )
            for r in self.revisions.list_revisions()
        ]
        return self.indexer.index_batch(docs)

    def test_rrf_ranking_strictly_invariant_to_250x_channel_scale_shift(self) -> None:
        """Multiplying BM25 or semantic raw scores by 250x preserves exact RRF ranking."""
        chunks = self._chunks()
        query = "1122.01-RMB 应收账款坏账计提与 2202.04-USD 应付暂估"
        base = self.retriever.retrieve(
            query, "auditor_lin", "ENG-2026-FIN-01", "2026-08-15T00:00:00Z", chunks, bypass_cache=True
        )
        scaled_lex = self.retriever.retrieve(
            query,
            "auditor_lin",
            "ENG-2026-FIN-01",
            "2026-08-15T00:00:00Z",
            chunks,
            lexical_scale_multiplier=250.0,
            bypass_cache=True,
        )
        scaled_sem = self.retriever.retrieve(
            query,
            "auditor_lin",
            "ENG-2026-FIN-01",
            "2026-08-15T00:00:00Z",
            chunks,
            semantic_scale_multiplier=250.0,
            bypass_cache=True,
        )
        self.assertEqual([h.chunk_id for h in base.hits], [h.chunk_id for h in scaled_lex.hits])
        self.assertEqual([h.chunk_id for h in base.hits], [h.chunk_id for h in scaled_sem.hits])
        self.assertAlmostEqual(
            base.hits[0].scores.fused_score, scaled_lex.hits[0].scores.fused_score, places=8
        )

    def test_ips_debiasing_lifts_underexposed_tail_evidence(self) -> None:
        """IPS exposure-bias correction lifts high-relevance tail evidence over rank-1 exposure."""
        doc_head = self.indexer.index_workpaper(
            WorkpaperSourceDoc("R-HEAD", "WP-H", "ENG-1", "旧热门", "INTERNAL", "应收账款 坏账计提 余额", 1)
        )[0]
        doc_tail = self.indexer.index_workpaper(
            WorkpaperSourceDoc("R-TAIL", "WP-T", "ENG-1", "新尾项", "INTERNAL", "应收账款 坏账计提 余额", 8)
        )[0]
        # Identical channel ranks (lex rank 1 vs 2, sem rank 2 vs 1 -> identical RRF base)
        lex_scores = {doc_head.chunk_id: 5.0, doc_tail.chunk_id: 4.9}
        sem_scores = {doc_head.chunk_id: 0.70, doc_tail.chunk_id: 0.71}
        no_ips = fuse_rrf_with_ips(
            [doc_head, doc_tail],
            lex_scores,
            sem_scores,
            RetrievalConfig(enable_ips_debias=False, lexical_weight=0.5, semantic_weight=0.5),
        )
        with_ips = fuse_rrf_with_ips(
            [doc_head, doc_tail],
            lex_scores,
            sem_scores,
            RetrievalConfig(enable_ips_debias=True, lexical_weight=0.5, semantic_weight=0.5, ips_gamma=0.7),
        )
        self.assertAlmostEqual(no_ips[0].scores.fused_score, no_ips[1].scores.fused_score, places=8)
        self.assertEqual(with_ips[0].chunk_id, doc_tail.chunk_id)
        self.assertGreater(with_ips[0].scores.fused_score, with_ips[1].scores.fused_score)

    def test_pre_filtering_excludes_core_unauthorized_and_superseded_before_scoring(self) -> None:
        chunks = self._chunks()
        res = self.retriever.retrieve(
            "1002.09-RMB 资金池票据贴现 1122.01-RMB 初稿 8.0%",
            "auditor_lin",
            "ENG-2026-FIN-01",
            "2026-08-15T00:00:00Z",
            chunks,
        )
        returned_revs = {h.revision_id for h in res.hits}
        self.assertNotIn("REV-CORE-V1", returned_revs)
        self.assertNotIn("REV-AR-V1", returned_revs)
        self.assertIn("REV-CORE-V1", res.blocked_revision_ids)
        self.assertIn("REV-AR-V1", res.pruned_revision_ids)

    def test_cache_hits_on_identical_state_and_invalidates_on_revision_or_config_change(self) -> None:
        """Cache hits when digests match, then invalidates upon revision supersede or config update."""
        chunks = self._chunks()
        r1 = self.retriever.retrieve(
            "1122.01-RMB 坏账计提", "auditor_lin", "ENG-2026-FIN-01", "2026-08-15T00:00:00Z", chunks
        )
        r2 = self.retriever.retrieve(
            "1122.01-RMB 坏账计提", "auditor_lin", "ENG-2026-FIN-01", "2026-08-15T00:00:00Z", chunks
        )
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(r1.cache_key, r2.cache_key)

        # Config update changes cache key
        self.retriever.update_config(RetrievalConfig(rrf_k=30, top_k=5))
        r3 = self.retriever.retrieve(
            "1122.01-RMB 坏账计提", "auditor_lin", "ENG-2026-FIN-01", "2026-08-15T00:00:00Z", chunks
        )
        self.assertFalse(r3.cache_hit)
        self.assertNotEqual(r1.cache_key, r3.cache_key)

        # Revision supersede changes lineage_digest and evicts stale V2 result
        self.revisions.register_revision(
            WorkpaperRevisionRecord(
                revision_id="REV-AR-V3",
                workpaper_id="WP-AR",
                engagement_id="ENG-2026-FIN-01",
                title="应收三版",
                clearance_level="INTERNAL",
                status="ACTIVE",
                supersedes_id="REV-AR-V2",
                effective_start="2026-08-01T00:00:00Z",
                effective_end="2027-01-01T00:00:00Z",
                content="科目 1122.01-RMB 三版复核确认坏账计提比例 15.0%。",
            )
        )
        r4 = self.retriever.retrieve(
            "1122.01-RMB 坏账计提", "auditor_lin", "ENG-2026-FIN-01", "2026-08-15T00:00:00Z", self._chunks()
        )
        self.assertFalse(r4.cache_hit)
        self.assertEqual(r4.hits[0].revision_id, "REV-AR-V3")

    def test_empty_eligible_pool_returns_empty_hits_cleanly(self) -> None:
        res = self.retriever.retrieve(
            "1122.01-RMB", "unknown_auditor", "ENG-2026-FIN-01", "2026-08-15T00:00:00Z", self._chunks()
        )
        self.assertEqual(res.eligible_chunk_count, 0)
        self.assertEqual(res.hits, ())
        self.assertGreater(res.blocked_unauthorized_count, 0)

    def test_invalid_retrieval_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetrievalConfig(bm25_k1=0.0).validate()
        with self.assertRaises(ValueError):
            RetrievalConfig(bm25_b=1.5).validate()
        with self.assertRaises(ValueError):
            RetrievalConfig(rrf_k=0).validate()


if __name__ == "__main__":
    unittest.main()
