"""Public service facade for project-team clearance ACL persistence and pre-retrieval pruning."""

from __future__ import annotations

from typing import Any, Sequence

from audit_rag_vault.core import VaultWalDB

from .acl_guard import ClearanceAclStore, is_in_half_open_window
from .contracts import (
    AclPruneSummary,
    ClearanceCandidate,
    ClearanceGrant,
)


class ClearanceAclGateService:
    """Manages project-team clearance grants in SQLite WAL and enforces pre-retrieval ACL pruning."""

    def __init__(self, db: VaultWalDB) -> None:
        self._store = ClearanceAclStore(db)

    def register_grant(self, grant: ClearanceGrant) -> ClearanceGrant:
        return self._store.upsert_grant(grant)

    def register_grants_from_dicts(self, records: Sequence[dict[str, Any]]) -> list[ClearanceGrant]:
        registered: list[ClearanceGrant] = []
        for item in records:
            grant = ClearanceGrant(
                grant_id=str(item["grant_id"]),
                auditor_id=str(item["auditor_id"]),
                role=str(item.get("role", "AUDITOR")),
                engagement_id=str(item["engagement_id"]),
                max_clearance=str(item["max_clearance"]),
                grant_start=str(item["grant_start"]),
                grant_end=str(item["grant_end"]),
                revoked=bool(item.get("revoked", False)),
            )
            registered.append(self._store.upsert_grant(grant))
        return registered

    def revoke_grant(self, grant_id: str) -> bool:
        return self._store.revoke_grant(grant_id)

    def list_grants(
        self,
        auditor_id: str | None = None,
        engagement_id: str | None = None,
    ) -> list[ClearanceGrant]:
        return self._store.list_grants(auditor_id=auditor_id, engagement_id=engagement_id)

    def active_grants_at(
        self,
        auditor_id: str,
        engagement_id: str,
        query_ts: str,
    ) -> list[ClearanceGrant]:
        return self._store.active_grants_at(auditor_id, engagement_id, query_ts)

    def acl_digest(self) -> str:
        return self._store.compute_acl_digest()

    def authorize_candidates(
        self,
        auditor_id: str,
        engagement_id: str,
        query_ts: str,
        candidates: Sequence[ClearanceCandidate],
    ) -> AclPruneSummary:
        """Prune unauthorized, cross-engagement, or window-expired candidates prior to retrieval."""
        return self._store.prune_candidates(
            auditor_id=auditor_id,
            engagement_id=engagement_id,
            query_ts=query_ts,
            candidates=candidates,
        )

    def verify_window_membership(self, query_ts: str, grant: ClearanceGrant) -> bool:
        from audit_rag_vault.core import parse_iso_utc

        if grant.revoked:
            return False
        return is_in_half_open_window(
            parse_iso_utc(query_ts),
            parse_iso_utc(grant.grant_start),
            parse_iso_utc(grant.grant_end),
        )
