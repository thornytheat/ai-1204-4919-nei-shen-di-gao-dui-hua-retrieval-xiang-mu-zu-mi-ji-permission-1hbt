"""Public service facade for workpaper revision lineage, expiry checks, and cache invalidation."""

from __future__ import annotations

from typing import Any, Sequence

from audit_rag_vault import __version__ as PACKAGE_VERSION
from audit_rag_vault.core import VaultWalDB

from .contracts import (
    CacheFingerprint,
    CycleCheckReport,
    EffectiveOverlapConflict,
    RevisionFilterResult,
    WorkpaperRevisionRecord,
)
from .lineage_graph import (
    RevisionLineageStore,
    build_cache_fingerprint,
    detect_effective_overlaps,
    detect_supersedes_cycles,
)


class RevisionExpiryChainService:
    """Manages SQLite WAL workpaper revision graphs, expiry validation, and fingerprint invalidation."""

    def __init__(self, db: VaultWalDB) -> None:
        self._store = RevisionLineageStore(db)

    def register_revision(
        self,
        record: WorkpaperRevisionRecord,
        auto_supersede_target: bool = True,
    ) -> WorkpaperRevisionRecord:
        return self._store.upsert_revision(record, auto_supersede_target=auto_supersede_target)

    def register_revisions_from_dicts(
        self,
        records: Sequence[dict[str, Any]],
    ) -> list[WorkpaperRevisionRecord]:
        registered: list[WorkpaperRevisionRecord] = []
        for item in records:
            rec = WorkpaperRevisionRecord(
                revision_id=str(item["revision_id"]),
                workpaper_id=str(item["workpaper_id"]),
                engagement_id=str(item["engagement_id"]),
                title=str(item["title"]),
                clearance_level=str(item["clearance_level"]),
                status=str(item.get("status", "ACTIVE")),
                supersedes_id=item.get("supersedes_id"),
                effective_start=str(item["effective_start"]),
                effective_end=str(item["effective_end"]),
                content=str(item["content"]),
                historical_exposure_rank=int(item.get("historical_exposure_rank", 1)),
            )
            registered.append(self._store.upsert_revision(rec, auto_supersede_target=True))
        return registered

    def revoke_revision(self, revision_id: str) -> bool:
        return self._store.revoke_revision(revision_id)

    def list_revisions(self, workpaper_id: str | None = None) -> list[WorkpaperRevisionRecord]:
        return self._store.list_revisions(workpaper_id=workpaper_id)

    def get_revision(self, revision_id: str) -> WorkpaperRevisionRecord | None:
        return self._store.get_revision(revision_id)

    def resolve_active_at(self, query_ts: str) -> RevisionFilterResult:
        return self._store.resolve_active_at(query_ts)

    def lineage_digest(self) -> str:
        return self._store.compute_lineage_digest()

    def cache_fingerprint(self, policy_digest: str) -> CacheFingerprint:
        return build_cache_fingerprint(
            code_version=PACKAGE_VERSION,
            policy_digest=policy_digest,
            lineage_digest=self._store.compute_lineage_digest(),
        )

    def check_graph_cycles(self, edges: dict[str, str | None]) -> CycleCheckReport:
        return detect_supersedes_cycles(edges)

    def check_window_overlaps(
        self,
        revisions: Sequence[WorkpaperRevisionRecord],
    ) -> list[EffectiveOverlapConflict]:
        return detect_effective_overlaps(revisions)
