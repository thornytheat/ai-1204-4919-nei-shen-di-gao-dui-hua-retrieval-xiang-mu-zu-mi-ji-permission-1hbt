"""Dedicated unit tests for M1 workpaper_chunk_indexer (including )."""

from __future__ import annotations

import unittest

from audit_rag_vault.workpaper_chunk_indexer.contracts import ChunkingConfig, WorkpaperSourceDoc
from audit_rag_vault.workpaper_chunk_indexer.service import WorkpaperChunkIndexerService


class TestWorkpaperChunkIndexer(unittest.TestCase):
    def setUp(self) -> None:
        self.service = WorkpaperChunkIndexerService(
            ChunkingConfig(max_chars=120, overlap_chars=24, min_chunk_chars=20)
        )

    def test_unicode_nfkc_combining_and_emoji_exact_offsets(self) -> None:
        """Mixed CJK/English, fullwidth currency, combining accent, and emoji keep exact [start, end)."""
        raw = "📌 科目 2202.04-USD 供应商 Cafe\u0301 Robotics 暂估 ￥１，２８０，５００．００ 与 €45,000.00 一致。"
        doc = WorkpaperSourceDoc(
            revision_id="REV-UNI-1",
            workpaper_id="WP-UNI",
            engagement_id="ENG-2026-FIN-01",
            title="混合字符测试底稿",
            clearance_level="INTERNAL",
            content=raw,
        )
        chunks = self.service.index_workpaper(doc)
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(raw[chunk.char_start : chunk.char_end], chunk.raw_text)
        for tok in chunk.tokens:
            self.assertEqual(
                raw[tok.char_start : tok.char_end],
                tok.raw_surface,
                f"Offset mismatch for token {tok}",
            )
        cafe_span = self.service.locate_normalized_substring(raw, "Cafe\u0301 Robotics")
        self.assertIsNotNone(cafe_span)
        assert cafe_span is not None
        self.assertEqual(raw[cafe_span[0] : cafe_span[1]], "Cafe\u0301 Robotics")

        amt_span = self.service.locate_normalized_substring(raw, "¥1,280,500.00")
        self.assertIsNotNone(amt_span)
        assert amt_span is not None
        self.assertEqual(raw[amt_span[0] : amt_span[1]], "￥１，２８０，５００．００")

    def test_subject_code_and_monetary_extraction(self) -> None:
        raw = "科目代码 1122.01-RMB 函证余额 ￥1,280,500.00，补提准备 12.5% 共计 ￥26,875.00，入库单 #GR-9921。"
        doc = WorkpaperSourceDoc(
            revision_id="REV-SUBJ-1",
            workpaper_id="WP-SUBJ",
            engagement_id="ENG-2026-FIN-01",
            title="科目与金额提取",
            clearance_level="INTERNAL",
            content=raw,
        )
        chunks = self.service.index_workpaper(doc)
        self.assertEqual(chunks[0].subject_codes, ("1122.01-rmb",))
        monetary_surfaces = [m.raw_surface for m in chunks[0].monetary_spans]
        self.assertIn("￥1,280,500.00", monetary_surfaces)
        self.assertIn("12.5%", monetary_surfaces)
        self.assertIn("￥26,875.00", monetary_surfaces)

    def test_multi_chunk_overlap_preserves_subject_codes_intact(self) -> None:
        raw = (
            "第一段核查华东大区应收账款明细并抽盘重要客户函证回函情况，发现部分客户存在跨期退货。"
            "第二段重点复核科目代码 1122.01-RMB 金额 ￥1,280,500.00 与账龄超期90天明细记录，核对无误。"
            "第三段补充说明应付账款科目 2202.04-USD 暂估入账金额 $412,300.00 对应的审计调整分录。"
        )
        service = WorkpaperChunkIndexerService(
            ChunkingConfig(max_chars=75, overlap_chars=18, min_chunk_chars=20)
        )
        doc = WorkpaperSourceDoc(
            revision_id="REV-MULTI-1",
            workpaper_id="WP-MULTI",
            engagement_id="ENG-2026-FIN-01",
            title="长底稿切片",
            clearance_level="INTERNAL",
            content=raw,
        )
        chunks = service.index_workpaper(doc)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertEqual(raw[chunk.char_start : chunk.char_end], chunk.raw_text)
            for tok in chunk.tokens:
                self.assertEqual(raw[tok.char_start : tok.char_end], tok.raw_surface)
        all_codes = {code for ch in chunks for code in ch.subject_codes}
        self.assertIn("1122.01-rmb", all_codes)
        self.assertIn("2202.04-usd", all_codes)

    def test_verify_raw_span_exact_and_mismatch_cases(self) -> None:
        raw = "科目 1002.09-RMB 票据贴现金额 ￥18,500,000.00。"
        start = raw.index("￥18,500,000.00")
        end = start + len("￥18,500,000.00")
        ok = self.service.verify_raw_span(raw, start, end, "￥18,500,000.00")
        self.assertTrue(ok.valid)
        self.assertEqual(ok.reason, "EXACT_MATCH")

        bad_text = self.service.verify_raw_span(raw, start, end, "￥18,000,000.00")
        self.assertFalse(bad_text.valid)
        self.assertEqual(bad_text.reason, "VERBATIM_MISMATCH")

        bad_bounds = self.service.verify_raw_span(raw, -1, 5, "科目")
        self.assertFalse(bad_bounds.valid)
        self.assertEqual(bad_bounds.reason, "SPAN_OUT_OF_BOUNDS")

    def test_empty_workpaper_returns_no_chunks(self) -> None:
        doc = WorkpaperSourceDoc(
            revision_id="REV-EMPTY",
            workpaper_id="WP-EMPTY",
            engagement_id="ENG-2026-FIN-01",
            title="空底稿",
            clearance_level="PUBLIC",
            content="",
        )
        self.assertEqual(self.service.index_workpaper(doc), [])

    def test_invalid_chunking_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkpaperChunkIndexerService(ChunkingConfig(max_chars=16, overlap_chars=4))
        with self.assertRaises(ValueError):
            WorkpaperChunkIndexerService(ChunkingConfig(max_chars=80, overlap_chars=80))


if __name__ == "__main__":
    unittest.main()
