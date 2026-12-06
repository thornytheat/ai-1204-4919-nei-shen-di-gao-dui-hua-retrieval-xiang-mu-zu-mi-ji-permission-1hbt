"""End-to-end integration tests covering the 7-module pipeline, CLI, and HTTP dispatch."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from audit_rag_vault.api import AuditVaultRouter, dispatch
from audit_rag_vault.cli import AuditRagVaultEngine, main as cli_main


class TestEndToEndAuditRagVault(unittest.TestCase):
    def test_full_pipeline_demo_and_cross_module_revision_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "e2e_vault.sqlite3"
            engine = AuditRagVaultEngine(db_path=db_path)
            try:
                self.assertEqual(engine.db.journal_mode(), "wal")
                demo = engine.run_demo()
                self.assertEqual(demo["mode"], "demo")
                self.assertEqual(demo["journal_summary"]["zero_leakage_violations"], 0)
                inv = demo["revision_invalidation_check"]
                self.assertFalse(inv["initial_cache_hit"])
                self.assertTrue(inv["repeat_cache_hit"])
                self.assertFalse(inv["post_supersede_cache_hit"])
                self.assertNotEqual(inv["old_lineage_digest"], inv["new_lineage_digest"])
                self.assertEqual(inv["new_top_revision"], "REV-AR-101-V3")

                # Multi-turn follow-up resolved coreference onto 1122.01-RMB without citing superseded V1
                fin_turns = demo["dialogues"][0]["turns"]
                self.assertTrue(fin_turns[1]["coreference_resolved"])
                self.assertIn("1122.01-RMB", fin_turns[1]["rewritten_query"])
                self.assertFalse(fin_turns[1]["abstained"])
                self.assertEqual(fin_turns[1]["cited_revision_ids"], ["REV-AR-101-V2"])
            finally:
                engine.close()

    def test_degraded_scenarios_fire_all_security_and_algorithmic_guards(self) -> None:
        engine = AuditRagVaultEngine(db_path=":memory:")
        try:
            deg = engine.run_degraded()
            self.assertTrue(deg["cyclic_supersedes"]["has_cycle"])
            self.assertTrue(deg["effective_overlap_conflict"]["blocked"])
            self.assertEqual(deg["effective_overlap_conflict"]["error_code"], "REVISION_WINDOW_OVERLAP")
            self.assertTrue(deg["unauthorized_core_probe"]["abstained"])
            self.assertEqual(deg["unauthorized_core_probe"]["abstention_code"], "ABSTAIN_UNAUTHORIZED")
            self.assertTrue(deg["expired_grant_boundary"]["abstained"])
            self.assertEqual(deg["expired_grant_boundary"]["abstention_code"], "ABSTAIN_UNAUTHORIZED")
            self.assertTrue(deg["superseded_draft_trap"]["abstained"])
            self.assertEqual(deg["superseded_draft_trap"]["abstention_code"], "ABSTAIN_SUPERSEDED_ONLY")
            self.assertTrue(deg["ood_out_of_scope"]["abstained"])
            self.assertEqual(deg["ood_out_of_scope"]["abstention_code"], "ABSTAIN_OOD_LOW_CONFIDENCE")
            self.assertTrue(deg["channel_scale_shift"]["ranking_invariant"])
            self.assertTrue(deg["unicode_financial_symbols"]["all_token_offsets_exact"])
            self.assertEqual(deg["unicode_financial_symbols"]["amount_raw_slice"], "￥１，２８０，５００．００")
            self.assertEqual(deg["journal_summary"]["zero_leakage_violations"], 0)
        finally:
            engine.close()

    def test_cli_demo_degraded_query_revise_and_journal_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "cli_test.sqlite3")
            export_path = str(Path(tmpdir) / "journal_export.json")

            for argv in (
                ["--db", db_path, "demo"],
                ["--db", ":memory:", "degraded"],
                [
                    "--db", db_path, "query",
                    "--auditor", "auditor_lin",
                    "--engagement", "ENG-2026-FIN-01",
                    "--ts", "2026-09-15T10:00:00Z",
                    "--question", "核查 1122.01-RMB 二轮复核坏账计提比例",
                ],
                ["--db", db_path, "revise", "--action", "revoke", "--revision-id", "REV-INV-402-V1"],
                ["--db", db_path, "journal", "--export", export_path],
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(argv)
                self.assertEqual(rc, 0, f"CLI failed for {argv}")
                parsed = json.loads(buf.getvalue())
                self.assertIsInstance(parsed, dict)

            self.assertTrue(Path(export_path).is_file())
            exported = json.loads(Path(export_path).read_text(encoding="utf-8"))
            self.assertGreaterEqual(exported["summary"]["total_queries"], 4)

    def test_http_dispatch_healthz_routes_query_and_conflict_handling(self) -> None:
        engine = AuditRagVaultEngine(db_path=":memory:")
        engine.load_sample_vault()
        router = AuditVaultRouter(engine)
        try:
            code, health = dispatch("GET", "/healthz", None, router=router)
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = dispatch("GET", "/routes", None, router=router)
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/healthz", paths)
            self.assertIn("/api/query", paths)
            self.assertIn("/api/revisions/register", paths)

            code, q_res = dispatch(
                "POST",
                "/api/query",
                {
                    "session_id": "HTTP-SES-1",
                    "auditor_id": "auditor_lin",
                    "engagement_id": "ENG-2026-FIN-01",
                    "query_ts": "2026-08-15T10:30:00Z",
                    "utterance": "请核查科目 2202.04-USD 应付账款海外设备暂估跨期少计负债",
                },
                router=router,
            )
            self.assertEqual(code, 200)
            self.assertFalse(q_res["abstained"])
            self.assertEqual(q_res["cited_revision_ids"], ["REV-AP-204-V1"])

            # Overlapping active window returns HTTP 409 CONFLICT
            code, err = dispatch(
                "POST",
                "/api/revisions/register",
                {
                    "revision_id": "REV-AP-204-CONFLICT",
                    "workpaper_id": "WP-AP-204",
                    "engagement_id": "ENG-2026-FIN-01",
                    "title": "冲突版本",
                    "clearance_level": "CONFIDENTIAL",
                    "status": "ACTIVE",
                    "supersedes_id": None,
                    "effective_start": "2026-06-01T00:00:00Z",
                    "effective_end": "2026-09-01T00:00:00Z",
                    "content": "测试冲突",
                },
                router=router,
            )
            self.assertEqual(code, 409)
            self.assertEqual(err["error"]["code"], "REVISION_WINDOW_OVERLAP")
        finally:
            engine.close()

    def test_http_dispatch_direct_module_endpoints_and_404(self) -> None:
        engine = AuditRagVaultEngine(db_path=":memory:")
        engine.load_sample_vault()
        router = AuditVaultRouter(engine)
        try:
            code, chunked = dispatch(
                "POST",
                "/api/index/chunk",
                {
                    "revision_id": "REV-HTTP-1",
                    "workpaper_id": "WP-HTTP",
                    "engagement_id": "ENG-2026-FIN-01",
                    "content": "科目 1122.01-RMB 余额 ￥１，２８０，５００．００。",
                },
                router=router,
            )
            self.assertEqual(code, 200)
            self.assertEqual(chunked["chunk_count"], 1)

            code, rw = dispatch(
                "POST",
                "/api/dialogue/rewrite",
                {
                    "session_id": "HTTP-RW",
                    "turns": [
                        {"turn_index": 1, "utterance": "核查 1122.01-RMB 应收账款余额"},
                        {"turn_index": 2, "utterance": "该科目坏账计提比例是多少"},
                    ],
                },
                router=router,
            )
            self.assertEqual(code, 200)
            self.assertTrue(rw["results"][1]["coreference_resolved"])

            code, acl_chk = dispatch(
                "POST",
                "/api/acl/check",
                {
                    "auditor_id": "intern_wu",
                    "engagement_id": "ENG-2026-FIN-01",
                    "query_ts": "2026-08-15T10:30:00Z",
                },
                router=router,
            )
            self.assertEqual(code, 200)
            self.assertNotIn("REV-CASH-309-V1", acl_chk["allowed_revision_ids"])

            code, missing = dispatch("GET", "/api/nonexistent", None, router=router)
            self.assertEqual(code, 404)
            self.assertEqual(missing["error"]["code"], "ROUTE_NOT_FOUND")
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
