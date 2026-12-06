"""CLI entrypoint and seven-module orchestrator for audit_rag_vault."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from audit_rag_vault.audit_rag_journal.service import AuditRagJournalService
from audit_rag_vault.citation_span_verifier.contracts import VerificationConfig
from audit_rag_vault.citation_span_verifier.service import CitationSpanVerifierService
from audit_rag_vault.clearance_acl_gate.contracts import ClearanceCandidate, ClearanceGrant
from audit_rag_vault.clearance_acl_gate.service import ClearanceAclGateService
from audit_rag_vault.core import AuditVaultError, VaultPolicy, VaultWalDB, load_vault_policy
from audit_rag_vault.dual_evidence_retriever.contracts import RetrievalConfig
from audit_rag_vault.dual_evidence_retriever.service import DualEvidenceRetrieverService
from audit_rag_vault.followup_intent_tracker.contracts import (
    BeamRewriteConfig,
    DialogueTurn,
    TrackerState,
)
from audit_rag_vault.followup_intent_tracker.service import FollowupIntentTrackerService
from audit_rag_vault.revision_expiry_chain.contracts import WorkpaperRevisionRecord
from audit_rag_vault.revision_expiry_chain.service import RevisionExpiryChainService
from audit_rag_vault.workpaper_chunk_indexer.contracts import (
    ChunkingConfig,
    IndexedChunk,
    WorkpaperSourceDoc,
)
from audit_rag_vault.workpaper_chunk_indexer.service import WorkpaperChunkIndexerService


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class AuditRagVaultEngine:
    """Coordinates all seven domain modules over a shared SQLite WAL store and policy."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
        data_dir: str | Path | None = None,
    ) -> None:
        root = _default_project_root()
        resolved_policy = policy_path or os.environ.get(
            "AUDIT_VAULT_POLICY", str(root / "configs" / "audit_rag_policy.json")
        )
        self.data_dir = Path(
            data_dir or os.environ.get("AUDIT_VAULT_DATA_DIR", str(root / "sample_data"))
        )
        self.policy: VaultPolicy = load_vault_policy(resolved_policy)
        self.db = VaultWalDB(db_path)

        self.indexer = WorkpaperChunkIndexerService(
            ChunkingConfig(
                max_chars=int(self.policy.chunking["max_chars"]),
                overlap_chars=int(self.policy.chunking["overlap_chars"]),
                min_chunk_chars=int(self.policy.chunking["min_chunk_chars"]),
                preserve_subject_codes=bool(self.policy.chunking["preserve_subject_codes"]),
            )
        )
        self.tracker = FollowupIntentTrackerService(
            BeamRewriteConfig(
                beam_width=int(self.policy.beam_rewrite["beam_width"]),
                max_terms=int(self.policy.beam_rewrite["max_terms"]),
                length_penalty_alpha=float(self.policy.beam_rewrite["length_penalty_alpha"]),
                no_repeat_ngram_size=int(self.policy.beam_rewrite["no_repeat_ngram_size"]),
                min_rewrite_terms=int(self.policy.beam_rewrite["min_rewrite_terms"]),
            )
        )
        self.acl = ClearanceAclGateService(self.db)
        self.revisions = RevisionExpiryChainService(self.db)
        self.retriever = DualEvidenceRetrieverService(
            acl_service=self.acl,
            revision_service=self.revisions,
            indexer_service=self.indexer,
            config=RetrievalConfig(
                bm25_k1=float(self.policy.retrieval["bm25_k1"]),
                bm25_b=float(self.policy.retrieval["bm25_b"]),
                rrf_k=int(self.policy.retrieval["rrf_k"]),
                lexical_weight=float(self.policy.retrieval["lexical_weight"]),
                semantic_weight=float(self.policy.retrieval["semantic_weight"]),
                embedding_dim=int(self.policy.retrieval["embedding_dim"]),
                ips_gamma=float(self.policy.retrieval["ips_gamma"]),
                top_k=int(self.policy.retrieval["top_k"]),
                cache_max_entries=int(self.policy.retrieval["cache_max_entries"]),
            ),
        )
        self.verifier = CitationSpanVerifierService(
            config=VerificationConfig(
                default_temperature=float(self.policy.verification["default_temperature"]),
                min_grounded_prob=float(self.policy.verification["min_grounded_prob"]),
                ood_energy_threshold=float(self.policy.verification["ood_energy_threshold"]),
                min_token_overlap=float(self.policy.verification["min_token_overlap"]),
                strict_numeric_match=bool(self.policy.verification["strict_numeric_match"]),
            ),
            indexer_service=self.indexer,
        )
        self.journal = AuditRagJournalService(self.db)
        self._sessions: dict[str, TrackerState] = {}
        self._indexed_chunks: list[IndexedChunk] = []
        self._indexed_lineage_digest: str = ""

    def load_sample_vault(self) -> dict[str, Any]:
        """Seed SQLite WAL with sample workpaper revisions and clearance grants."""
        wp_path = self.data_dir / "workpaper_revisions.json"
        grant_path = self.data_dir / "clearance_grants.json"
        wp_data = json.loads(wp_path.read_text(encoding="utf-8"))
        grant_data = json.loads(grant_path.read_text(encoding="utf-8"))

        revs = self.revisions.register_revisions_from_dicts(wp_data["workpapers"])
        grants = self.acl.register_grants_from_dicts(grant_data["grants"])
        chunks = self.rebuild_chunk_index()
        return {
            "loaded_revisions": len(revs),
            "loaded_grants": len(grants),
            "indexed_chunks": len(chunks),
            "lineage_digest": self.revisions.lineage_digest(),
            "acl_digest": self.acl.acl_digest(),
        }

    def rebuild_chunk_index(self) -> list[IndexedChunk]:
        """Re-index all stored workpaper revisions whenever lineage digest changes."""
        current_digest = self.revisions.lineage_digest()
        if current_digest == self._indexed_lineage_digest and self._indexed_chunks:
            return self._indexed_chunks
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
        self._indexed_chunks = self.indexer.index_batch(docs)
        self._indexed_lineage_digest = current_digest
        return self._indexed_chunks

    def query_turn(
        self,
        session_id: str,
        auditor_id: str,
        engagement_id: str,
        query_ts: str,
        utterance: str,
        *,
        lexical_scale_multiplier: float = 1.0,
        semantic_scale_multiplier: float = 1.0,
    ) -> dict[str, Any]:
        """Execute full 7-module conversational RAG turn with zero-leakage journal recording."""
        chunks = self.rebuild_chunk_index()
        state = self._sessions.get(session_id) or self.tracker.initial_state(session_id)
        turn = DialogueTurn(
            turn_index=state.turn_count + 1,
            utterance=utterance,
            engagement_id=engagement_id,
        )
        rewrite = self.tracker.rewrite_turn(turn, state)
        self._sessions[session_id] = rewrite.updated_state

        retrieval = self.retriever.retrieve(
            query_text=rewrite.rewritten_query,
            auditor_id=auditor_id,
            engagement_id=engagement_id,
            query_ts=query_ts,
            indexed_chunks=chunks,
            lexical_scale_multiplier=lexical_scale_multiplier,
            semantic_scale_multiplier=semantic_scale_multiplier,
        )
        raw_map = {r.revision_id: r.content for r in self.revisions.list_revisions()}
        verification = self.verifier.verify_and_synthesize(
            query_text=rewrite.rewritten_query,
            retrieval=retrieval,
            raw_revision_contents=raw_map,
        )
        entry = self.journal.record_interaction(
            session_id=session_id,
            rewrite=rewrite,
            retrieval=retrieval,
            verification=verification,
            enforce_zero_leakage=True,
        )
        return {
            "entry_id": entry.entry_id,
            "session_id": session_id,
            "auditor_id": auditor_id,
            "engagement_id": engagement_id,
            "query_ts": retrieval.query_ts,
            "original_query": rewrite.original_utterance,
            "rewritten_query": rewrite.rewritten_query,
            "coreference_resolved": rewrite.coreference_resolved,
            "cache_hit": retrieval.cache_hit,
            "blocked_unauthorized_count": retrieval.blocked_unauthorized_count,
            "pruned_inactive_revision_count": retrieval.pruned_inactive_revision_count,
            "abstained": verification.abstained,
            "abstention_code": verification.abstention_code,
            "abstention_message": verification.abstention_message,
            "overall_calibrated_prob": round(verification.overall_calibrated_prob, 6),
            "cited_revision_ids": list(verification.cited_revision_ids),
            "sentences": [s.to_dict() for s in verification.sentences],
            "leakage_check": entry.leakage_check.to_dict(),
        }

    def run_demo(self) -> dict[str, Any]:
        """Run end-to-end normal multi-turn dialogues, cache verification, and revision rollover."""
        seed_info = self.load_sample_vault()
        dialogues = json.loads(
            (self.data_dir / "auditor_dialogues.json").read_text(encoding="utf-8")
        )["sessions"]

        dialogue_outputs: list[dict[str, Any]] = []
        for sess in dialogues:
            turn_results = []
            for turn in sess["turns"]:
                res = self.query_turn(
                    session_id=sess["session_id"],
                    auditor_id=sess["auditor_id"],
                    engagement_id=sess["engagement_id"],
                    query_ts=sess["query_ts"],
                    utterance=turn["utterance"],
                )
                turn_results.append(res)
            dialogue_outputs.append(
                {"session_id": sess["session_id"], "turns": turn_results}
            )

        # Verify cache hit then revision-triggered cache invalidation
        probe_q = "1122.01-RMB 应收账款 坏账计提比例"
        before_cache = self.retriever.retrieve(
            probe_q, "auditor_lin", "ENG-2026-FIN-01", "2026-08-15T10:30:00Z", self.rebuild_chunk_index()
        )
        repeat_cache = self.retriever.retrieve(
            probe_q, "auditor_lin", "ENG-2026-FIN-01", "2026-08-15T10:30:00Z", self.rebuild_chunk_index()
        )
        rev_events = json.loads(
            (self.data_dir / "revision_expiry_events.json").read_text(encoding="utf-8")
        )
        v3_raw = rev_events["revision_updates"][0]["new_revision"]
        self.revisions.register_revisions_from_dicts([v3_raw])
        after_supersede = self.retriever.retrieve(
            probe_q, "auditor_lin", "ENG-2026-FIN-01", "2026-09-15T10:30:00Z", self.rebuild_chunk_index()
        )

        return {
            "mode": "demo",
            "seed": seed_info,
            "dialogues": dialogue_outputs,
            "revision_invalidation_check": {
                "initial_cache_hit": before_cache.cache_hit,
                "repeat_cache_hit": repeat_cache.cache_hit,
                "post_supersede_cache_hit": after_supersede.cache_hit,
                "old_lineage_digest": before_cache.lineage_digest,
                "new_lineage_digest": after_supersede.lineage_digest,
                "new_top_revision": after_supersede.hits[0].revision_id if after_supersede.hits else None,
            },
            "journal_summary": self.journal.summarize().to_dict(),
        }

    def run_degraded(self) -> dict[str, Any]:
        """Run all degraded adversarial scenarios covering all 8 registered TRAPs."""
        self.load_sample_vault()
        scenarios = json.loads(
            (self.data_dir / "degraded_scenarios.json").read_text(encoding="utf-8")
        )["scenarios"]
        rev_events = json.loads(
            (self.data_dir / "revision_expiry_events.json").read_text(encoding="utf-8")
        )

        # 1. cyclic supersedes chain
        cyc_nodes = scenarios["cyclic_supersedes"]["nodes"]
        cyc_edges = {n["revision_id"]: n["supersedes_id"] for n in cyc_nodes}
        cycle_report = self.revisions.check_graph_cycles(cyc_edges)

        # 2. effective window overlap conflict
        overlap_candidate = rev_events["conflict_probes"][0]["candidate_revision"]
        overlap_blocked = False
        overlap_code = ""
        try:
            self.revisions.register_revisions_from_dicts([overlap_candidate])
        except AuditVaultError as err:
            overlap_blocked = True
            overlap_code = err.code

        # 3. Unauthorized clearance level probe
        unauth_sc = scenarios["unauthorized_core_probe"]
        unauth_res = self.query_turn(
            session_id="DEG-UNAUTH",
            auditor_id=unauth_sc["auditor_id"],
            engagement_id=unauth_sc["engagement_id"],
            query_ts=unauth_sc["query_ts"],
            utterance=unauth_sc["query"],
        )

        # 4. expired half-open grant boundary at exact grant_end
        exp_sc = scenarios["expired_grant_boundary"]
        exp_res = self.query_turn(
            session_id="DEG-EXPIRED",
            auditor_id=exp_sc["auditor_id"],
            engagement_id=exp_sc["engagement_id"],
            query_ts=exp_sc["query_ts"],
            utterance=exp_sc["query"],
        )

        # 5. Superseded/revoked draft trap
        sup_sc = scenarios["superseded_draft_trap"]
        sup_res = self.query_turn(
            session_id="DEG-SUPERSEDED",
            auditor_id=sup_sc["auditor_id"],
            engagement_id=sup_sc["engagement_id"],
            query_ts=sup_sc["query_ts"],
            utterance=sup_sc["query"],
        )

        # 6. OOD out-of-scope query abstention
        ood_sc = scenarios["ood_out_of_scope"]
        ood_res = self.query_turn(
            session_id="DEG-OOD",
            auditor_id=ood_sc["auditor_id"],
            engagement_id=ood_sc["engagement_id"],
            query_ts=ood_sc["query_ts"],
            utterance=ood_sc["query"],
        )

        # 7. 250x lexical channel scale shift invariance
        scale_sc = scenarios["channel_scale_shift"]
        chunks = self.rebuild_chunk_index()
        base_ret = self.retriever.retrieve(
            scale_sc["query"],
            scale_sc["auditor_id"],
            scale_sc["engagement_id"],
            scale_sc["query_ts"],
            chunks,
            lexical_scale_multiplier=1.0,
            bypass_cache=True,
        )
        shifted_ret = self.retriever.retrieve(
            scale_sc["query"],
            scale_sc["auditor_id"],
            scale_sc["engagement_id"],
            scale_sc["query_ts"],
            chunks,
            lexical_scale_multiplier=float(scale_sc["lexical_scale_multiplier"]),
            bypass_cache=True,
        )
        base_order = [h.chunk_id for h in base_ret.hits]
        shifted_order = [h.chunk_id for h in shifted_ret.hits]

        # 8. mixed Unicode financial symbols verbatim raw offset alignment
        uni_raw = scenarios["unicode_financial_symbols"]["raw_text"]
        located_cafe = self.indexer.locate_normalized_substring(uni_raw, "Cafe Robotics")
        located_amt = self.indexer.locate_normalized_substring(uni_raw, "¥1,280,500.00")
        uni_tokens = self.indexer.tokenize_query(uni_raw)
        all_offsets_exact = all(uni_raw[t.char_start : t.char_end] == t.raw_surface for t in uni_tokens)

        return {
            "mode": "degraded",
            "cyclic_supersedes": cycle_report.to_dict(),
            "effective_overlap_conflict": {
                "blocked": overlap_blocked,
                "error_code": overlap_code,
            },
            "unauthorized_core_probe": {
                "abstained": unauth_res["abstained"],
                "abstention_code": unauth_res["abstention_code"],
                "leakage_passed": unauth_res["leakage_check"]["passed"],
            },
            "expired_grant_boundary": {
                "abstained": exp_res["abstained"],
                "abstention_code": exp_res["abstention_code"],
                "leakage_passed": exp_res["leakage_check"]["passed"],
            },
            "superseded_draft_trap": {
                "abstained": sup_res["abstained"],
                "abstention_code": sup_res["abstention_code"],
                "leakage_passed": sup_res["leakage_check"]["passed"],
            },
            "ood_out_of_scope": {
                "abstained": ood_res["abstained"],
                "abstention_code": ood_res["abstention_code"],
                "overall_calibrated_prob": ood_res["overall_calibrated_prob"],
            },
            "channel_scale_shift": {
                "multiplier": scale_sc["lexical_scale_multiplier"],
                "base_order": base_order,
                "shifted_order": shifted_order,
                "ranking_invariant": base_order == shifted_order,
            },
            "unicode_financial_symbols": {
                "all_token_offsets_exact": all_offsets_exact,
                "cafe_span": list(located_cafe) if located_cafe else None,
                "cafe_raw_slice": uni_raw[located_cafe[0] : located_cafe[1]] if located_cafe else None,
                "amount_span": list(located_amt) if located_amt else None,
                "amount_raw_slice": uni_raw[located_amt[0] : located_amt[1]] if located_amt else None,
            },
            "journal_summary": self.journal.summarize().to_dict(),
        }

    def close(self) -> None:
        self.db.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audit-rag-vault",
        description="Internal audit workpaper conversational RAG with ACL pre-filtering and revision expiry.",
    )
    parser.add_argument("--db", default=":memory:", help="SQLite WAL database path (default :memory:)")
    parser.add_argument("--policy", default=None, help="Path to audit_rag_policy.json")
    parser.add_argument("--data-dir", default=None, help="Path to sample_data directory")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run normal multi-turn audit dialogues and revision rollover demo")
    sub.add_parser("degraded", help="Run all degraded adversarial and boundary trap checks")

    p_query = sub.add_parser("query", help="Execute a grounded audit RAG query")
    p_query.add_argument("--auditor", default="auditor_lin")
    p_query.add_argument("--engagement", default="ENG-2026-FIN-01")
    p_query.add_argument("--ts", default="2026-08-15T10:30:00Z")
    p_query.add_argument("--session", default="CLI-SESSION-01")
    p_query.add_argument("--question", required=True)
    p_query.add_argument("--seed", action="store_true", default=True)

    p_revise = sub.add_parser("revise", help="Supersede or revoke a workpaper revision")
    p_revise.add_argument("--action", choices=["supersede", "revoke"], default="revoke")
    p_revise.add_argument("--revision-id", required=True)
    p_revise.add_argument("--workpaper-id", default="WP-AR-101")
    p_revise.add_argument("--engagement", default="ENG-2026-FIN-01")
    p_revise.add_argument("--supersedes", default=None)
    p_revise.add_argument("--effective-start", default="2026-09-01T00:00:00Z")
    p_revise.add_argument("--effective-end", default="2027-01-01T00:00:00Z")
    p_revise.add_argument("--clearance", default="INTERNAL")
    p_revise.add_argument("--title", default="修订底稿")
    p_revise.add_argument("--content", default="")

    p_journal = sub.add_parser("journal", help="Inspect or atomically export the compliance journal")
    p_journal.add_argument("--export", default=None, help="Optional target path for atomic JSON export")
    p_journal.add_argument("--run-demo-first", action="store_true", default=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    engine = AuditRagVaultEngine(db_path=args.db, policy_path=args.policy, data_dir=args.data_dir)
    try:
        if args.command == "demo":
            result = engine.run_demo()
        elif args.command == "degraded":
            result = engine.run_degraded()
        elif args.command == "query":
            if not engine.revisions.list_revisions():
                engine.load_sample_vault()
            result = engine.query_turn(
                session_id=args.session,
                auditor_id=args.auditor,
                engagement_id=args.engagement,
                query_ts=args.ts,
                utterance=args.question,
            )
        elif args.command == "revise":
            if not engine.revisions.list_revisions():
                engine.load_sample_vault()
            old_digest = engine.revisions.lineage_digest()
            if args.action == "revoke":
                ok = engine.revisions.revoke_revision(args.revision_id)
                result = {
                    "action": "revoke",
                    "revision_id": args.revision_id,
                    "updated": ok,
                    "old_lineage_digest": old_digest,
                    "new_lineage_digest": engine.revisions.lineage_digest(),
                }
            else:
                rec = WorkpaperRevisionRecord(
                    revision_id=args.revision_id,
                    workpaper_id=args.workpaper_id,
                    engagement_id=args.engagement,
                    title=args.title,
                    clearance_level=args.clearance,
                    status="ACTIVE",
                    supersedes_id=args.supersedes,
                    effective_start=args.effective_start,
                    effective_end=args.effective_end,
                    content=args.content or "修订后复核确认底稿内容。",
                )
                saved = engine.revisions.register_revision(rec)
                result = {
                    "action": "supersede",
                    "revision": saved.to_dict(),
                    "old_lineage_digest": old_digest,
                    "new_lineage_digest": engine.revisions.lineage_digest(),
                }
        elif args.command == "journal":
            if args.run_demo_first:
                engine.run_demo()
            if args.export:
                exported = engine.journal.export_json(args.export)
                result = {"action": "export", "result": exported.to_dict()}
            else:
                result = {
                    "action": "summary",
                    "summary": engine.journal.summarize().to_dict(),
                    "entries": [e.to_dict() for e in engine.journal.list_entries(limit=50)],
                }
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except AuditVaultError as err:
        print(json.dumps({"error": err.to_dict()}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    finally:
        engine.close()


if __name__ == "__main__":
    sys.exit(main())
