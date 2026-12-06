"""Stdlib ThreadingHTTPServer API and pure dispatch(method, path, payload) router for audit_rag_vault."""

from __future__ import annotations

import json
import os
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from audit_rag_vault import __version__ as PACKAGE_VERSION
from audit_rag_vault.clearance_acl_gate.contracts import ClearanceCandidate, ClearanceGrant
from audit_rag_vault.cli import AuditRagVaultEngine
from audit_rag_vault.core import AuditVaultError
from audit_rag_vault.followup_intent_tracker.contracts import DialogueTurn
from audit_rag_vault.revision_expiry_chain.contracts import WorkpaperRevisionRecord
from audit_rag_vault.workpaper_chunk_indexer.contracts import WorkpaperSourceDoc

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness & SQLite WAL readiness probe"},
    {"method": "GET", "path": "/routes", "summary": "List all registered HTTP API endpoints"},
    {"method": "GET", "path": "/api/revisions", "summary": "List persisted workpaper revisions"},
    {"method": "GET", "path": "/api/grants", "summary": "List project-team clearance grants"},
    {"method": "GET", "path": "/api/journal", "summary": "Read compliance journal entries and summary"},
    {"method": "POST", "path": "/api/index/chunk", "summary": "M1 chunk & exact offset index a raw workpaper"},
    {"method": "POST", "path": "/api/dialogue/rewrite", "summary": "M2 multi-turn follow-up beam query rewrite"},
    {"method": "POST", "path": "/api/acl/grant", "summary": "M3 register project-team clearance grant"},
    {"method": "POST", "path": "/api/acl/check", "summary": "M3 evaluate half-open ACL pre-filtering"},
    {"method": "POST", "path": "/api/retrieve", "summary": "M4 pre-filtered BM25 + semantic RRF retrieval"},
    {"method": "POST", "path": "/api/revisions/register", "summary": "M5 register or supersede workpaper revision"},
    {"method": "POST", "path": "/api/revisions/revoke", "summary": "M5 revoke revision and invalidate cache"},
    {"method": "POST", "path": "/api/verify", "summary": "M6 sentence-level citation span & OOD verification"},
    {"method": "POST", "path": "/api/query", "summary": "End-to-end 7-module grounded audit RAG query"},
    {"method": "POST", "path": "/api/journal/export", "summary": "M7 atomic JSON compliance ledger export"},
    {"method": "POST", "path": "/api/demo", "summary": "Execute full normal multi-turn audit demo"},
    {"method": "POST", "path": "/api/degraded", "summary": "Execute all degraded boundary/trap probes"},
)


class AuditVaultRouter:
    """Thread-safe pure dispatcher decoupling HTTP transport from domain orchestration."""

    def __init__(self, engine: AuditRagVaultEngine) -> None:
        self.engine = engine
        self._lock = threading.RLock()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        verb = method.upper().strip()
        parsed = urllib.parse.urlsplit(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query_params = urllib.parse.parse_qs(parsed.query)
        body = payload if isinstance(payload, dict) else {}

        with self._lock:
            try:
                if verb == "GET" and path == "/healthz":
                    return (
                        int(HTTPStatus.OK),
                        {
                            "status": "ok",
                            "service": "audit-rag-vault",
                            "version": PACKAGE_VERSION,
                            "journal_mode": self.engine.db.journal_mode(),
                            "policy_version": self.engine.policy.policy_version,
                            "revision_count": len(self.engine.revisions.list_revisions()),
                            "grant_count": len(self.engine.acl.list_grants()),
                        },
                    )
                if verb == "GET" and path == "/routes":
                    return (int(HTTPStatus.OK), {"routes": list(ROUTE_CATALOG)})

                if verb == "GET" and path == "/api/revisions":
                    wp_id = query_params.get("workpaper_id", [None])[0]
                    revs = self.engine.revisions.list_revisions(workpaper_id=wp_id)
                    return (
                        int(HTTPStatus.OK),
                        {
                            "lineage_digest": self.engine.revisions.lineage_digest(),
                            "revisions": [r.to_dict() for r in revs],
                        },
                    )

                if verb == "GET" and path == "/api/grants":
                    aud = query_params.get("auditor_id", [None])[0]
                    eng = query_params.get("engagement_id", [None])[0]
                    grants = self.engine.acl.list_grants(auditor_id=aud, engagement_id=eng)
                    return (
                        int(HTTPStatus.OK),
                        {
                            "acl_digest": self.engine.acl.acl_digest(),
                            "grants": [g.to_dict() for g in grants],
                        },
                    )

                if verb == "GET" and path == "/api/journal":
                    sess = query_params.get("session_id", [None])[0]
                    aud = query_params.get("auditor_id", [None])[0]
                    entries = self.engine.journal.list_entries(session_id=sess, auditor_id=aud, limit=100)
                    return (
                        int(HTTPStatus.OK),
                        {
                            "summary": self.engine.journal.summarize().to_dict(),
                            "entries": [e.to_dict() for e in entries],
                        },
                    )

                if verb == "POST" and path == "/api/index/chunk":
                    doc = WorkpaperSourceDoc(
                        revision_id=str(body["revision_id"]),
                        workpaper_id=str(body["workpaper_id"]),
                        engagement_id=str(body["engagement_id"]),
                        title=str(body.get("title", "")),
                        clearance_level=str(body.get("clearance_level", "INTERNAL")),
                        content=str(body["content"]),
                        historical_exposure_rank=int(body.get("historical_exposure_rank", 1)),
                    )
                    chunks = self.engine.indexer.index_workpaper(doc)
                    return (
                        int(HTTPStatus.OK),
                        {"chunk_count": len(chunks), "chunks": [c.to_dict() for c in chunks]},
                    )

                if verb == "POST" and path == "/api/dialogue/rewrite":
                    session_id = str(body.get("session_id", "API-SESSION"))
                    turns_raw = body.get("turns") or [
                        {"turn_index": 1, "utterance": str(body.get("utterance", ""))}
                    ]
                    turns = [
                        DialogueTurn(
                            turn_index=int(t.get("turn_index", idx + 1)),
                            utterance=str(t["utterance"]),
                            engagement_id=str(t.get("engagement_id", "")),
                        )
                        for idx, t in enumerate(turns_raw)
                    ]
                    results = self.engine.tracker.run_dialogue(session_id, turns)
                    return (
                        int(HTTPStatus.OK),
                        {"session_id": session_id, "results": [r.to_dict() for r in results]},
                    )

                if verb == "POST" and path == "/api/acl/grant":
                    grant = ClearanceGrant(
                        grant_id=str(body["grant_id"]),
                        auditor_id=str(body["auditor_id"]),
                        role=str(body.get("role", "AUDITOR")),
                        engagement_id=str(body["engagement_id"]),
                        max_clearance=str(body["max_clearance"]),
                        grant_start=str(body["grant_start"]),
                        grant_end=str(body["grant_end"]),
                        revoked=bool(body.get("revoked", False)),
                    )
                    saved = self.engine.acl.register_grant(grant)
                    return (
                        int(HTTPStatus.OK),
                        {"grant": saved.to_dict(), "acl_digest": self.engine.acl.acl_digest()},
                    )

                if verb == "POST" and path == "/api/acl/check":
                    candidates = [
                        ClearanceCandidate(
                            revision_id=r.revision_id,
                            workpaper_id=r.workpaper_id,
                            engagement_id=r.engagement_id,
                            clearance_level=r.clearance_level,
                        )
                        for r in self.engine.revisions.list_revisions()
                    ]
                    summary = self.engine.acl.authorize_candidates(
                        auditor_id=str(body["auditor_id"]),
                        engagement_id=str(body["engagement_id"]),
                        query_ts=str(body["query_ts"]),
                        candidates=candidates,
                    )
                    return (int(HTTPStatus.OK), summary.to_dict())

                if verb == "POST" and path == "/api/revisions/register":
                    rec = WorkpaperRevisionRecord(
                        revision_id=str(body["revision_id"]),
                        workpaper_id=str(body["workpaper_id"]),
                        engagement_id=str(body["engagement_id"]),
                        title=str(body["title"]),
                        clearance_level=str(body["clearance_level"]),
                        status=str(body.get("status", "ACTIVE")),
                        supersedes_id=body.get("supersedes_id"),
                        effective_start=str(body["effective_start"]),
                        effective_end=str(body["effective_end"]),
                        content=str(body["content"]),
                        historical_exposure_rank=int(body.get("historical_exposure_rank", 1)),
                    )
                    saved = self.engine.revisions.register_revision(rec)
                    self.engine.rebuild_chunk_index()
                    return (
                        int(HTTPStatus.OK),
                        {
                            "revision": saved.to_dict(),
                            "lineage_digest": self.engine.revisions.lineage_digest(),
                        },
                    )

                if verb == "POST" and path == "/api/revisions/revoke":
                    rev_id = str(body["revision_id"])
                    updated = self.engine.revisions.revoke_revision(rev_id)
                    self.engine.rebuild_chunk_index()
                    return (
                        int(HTTPStatus.OK),
                        {
                            "revision_id": rev_id,
                            "revoked": updated,
                            "lineage_digest": self.engine.revisions.lineage_digest(),
                        },
                    )

                if verb == "POST" and path == "/api/retrieve":
                    chunks = self.engine.rebuild_chunk_index()
                    res = self.engine.retriever.retrieve(
                        query_text=str(body["query_text"]),
                        auditor_id=str(body["auditor_id"]),
                        engagement_id=str(body["engagement_id"]),
                        query_ts=str(body["query_ts"]),
                        indexed_chunks=chunks,
                        lexical_scale_multiplier=float(body.get("lexical_scale_multiplier", 1.0)),
                        semantic_scale_multiplier=float(body.get("semantic_scale_multiplier", 1.0)),
                    )
                    return (int(HTTPStatus.OK), res.to_dict())

                if verb == "POST" and path == "/api/verify":
                    chunks = self.engine.rebuild_chunk_index()
                    ret = self.engine.retriever.retrieve(
                        query_text=str(body["query_text"]),
                        auditor_id=str(body["auditor_id"]),
                        engagement_id=str(body["engagement_id"]),
                        query_ts=str(body["query_ts"]),
                        indexed_chunks=chunks,
                    )
                    raw_map = {r.revision_id: r.content for r in self.engine.revisions.list_revisions()}
                    report = self.engine.verifier.verify_and_synthesize(
                        query_text=str(body["query_text"]),
                        retrieval=ret,
                        raw_revision_contents=raw_map,
                    )
                    return (int(HTTPStatus.OK), report.to_dict())

                if verb == "POST" and path == "/api/query":
                    result = self.engine.query_turn(
                        session_id=str(body.get("session_id", "API-SES-01")),
                        auditor_id=str(body["auditor_id"]),
                        engagement_id=str(body["engagement_id"]),
                        query_ts=str(body["query_ts"]),
                        utterance=str(body["utterance"]),
                    )
                    return (int(HTTPStatus.OK), result)

                if verb == "POST" and path == "/api/journal/export":
                    export_path = str(body.get("export_path", "./data/compliance_journal_export.json"))
                    exported = self.engine.journal.export_json(export_path)
                    return (int(HTTPStatus.OK), exported.to_dict())

                if verb == "POST" and path == "/api/demo":
                    return (int(HTTPStatus.OK), self.engine.run_demo())

                if verb == "POST" and path == "/api/degraded":
                    return (int(HTTPStatus.OK), self.engine.run_degraded())

                return (
                    int(HTTPStatus.NOT_FOUND),
                    {"error": {"code": "ROUTE_NOT_FOUND", "message": f"{verb} {path} not found"}},
                )
            except KeyError as missing:
                return (
                    int(HTTPStatus.BAD_REQUEST),
                    {
                        "error": {
                            "code": "MISSING_REQUIRED_FIELD",
                            "message": f"Missing required payload field: {missing}",
                        }
                    },
                )
            except AuditVaultError as err:
                if err.code in {"REVISION_CYCLE_DETECTED", "REVISION_WINDOW_OVERLAP"}:
                    status = int(HTTPStatus.CONFLICT)
                elif err.code == "SUPERSEDE_TARGET_NOT_FOUND":
                    status = int(HTTPStatus.NOT_FOUND)
                elif err.code in {
                    "SUPERSEDE_ENGAGEMENT_SCOPE_MISMATCH",
                    "SUPERSEDE_WORKPAPER_MISMATCH",
                }:
                    status = int(HTTPStatus.FORBIDDEN)
                elif err.code == "QUERY_VERSION_PIN_DRIFT":
                    status = int(HTTPStatus.CONFLICT)
                else:
                    status = int(HTTPStatus.BAD_REQUEST)
                return (status, {"error": err.to_dict()})
            except ValueError as err:
                return (
                    int(HTTPStatus.BAD_REQUEST),
                    {"error": {"code": "INVALID_INPUT", "message": str(err)}},
                )


_DEFAULT_ROUTER: AuditVaultRouter | None = None


def get_default_router() -> AuditVaultRouter:
    global _DEFAULT_ROUTER
    if _DEFAULT_ROUTER is None:
        db_path = os.environ.get("AUDIT_VAULT_DB", ":memory:")
        engine = AuditRagVaultEngine(db_path=db_path)
        if not engine.revisions.list_revisions():
            engine.load_sample_vault()
        _DEFAULT_ROUTER = AuditVaultRouter(engine)
    return _DEFAULT_ROUTER


def dispatch(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    router: AuditVaultRouter | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure HTTP dispatch entrypoint usable directly from unit tests or HTTP handler."""
    active_router = router or get_default_router()
    return active_router.dispatch(method, path, payload)


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    router: AuditVaultRouter | None = None,
) -> ThreadingHTTPServer:
    active_router = router or get_default_router()

    class VaultRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status_code, body = active_router.dispatch("GET", self.path, None)
            self._send_json(status_code, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed_body = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
            except json.JSONDecodeError:
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {"error": {"code": "INVALID_JSON", "message": "Request body must be valid JSON"}},
                )
                return
            status_code, body = active_router.dispatch("POST", self.path, parsed_body)
            self._send_json(status_code, body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), VaultRequestHandler)


def main() -> None:
    host = os.environ.get("AUDIT_VAULT_HOST", "0.0.0.0")
    port = int(os.environ.get("AUDIT_VAULT_PORT", "8000"))
    server = create_server(host=host, port=port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
