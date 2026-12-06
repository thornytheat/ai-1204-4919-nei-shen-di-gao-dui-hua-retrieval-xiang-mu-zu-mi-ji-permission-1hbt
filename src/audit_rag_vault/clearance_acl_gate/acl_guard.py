"""SQLite WAL grant store and half-open [grant_start, grant_end) authorization guard."""

from __future__ import annotations

import datetime as dt
from typing import Sequence

from audit_rag_vault.core import (
    AuditVaultError,
    VaultWalDB,
    compute_stable_digest,
    parse_iso_utc,
)

from .contracts import (
    AclDecision,
    AclPruneSummary,
    ClearanceCandidate,
    ClearanceGrant,
    clearance_rank,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS clearance_grants (
    grant_id TEXT PRIMARY KEY,
    auditor_id TEXT NOT NULL,
    role TEXT NOT NULL,
    engagement_id TEXT NOT NULL,
    max_clearance TEXT NOT NULL,
    grant_start TEXT NOT NULL,
    grant_end TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_grants_auditor_eng
    ON clearance_grants (auditor_id, engagement_id);
"""


def is_in_half_open_window(
    query_dt: dt.datetime,
    start_dt: dt.datetime,
    end_dt: dt.datetime,
) -> bool:
    """Strictly enforce half-open interval semantics: start_dt <= query_dt < end_dt.

    Exact grant_start is included while exact grant_end is excluded so abutting windows
    [t0, t1) and [t1, t2) never double-authorize or leave gaps at t1.
    """
    return start_dt <= query_dt < end_dt


def validate_grant_window(grant: ClearanceGrant) -> tuple[dt.datetime, dt.datetime]:
    """Validate clearance tier and ensure grant_start < grant_end strictly."""
    clearance_rank(grant.max_clearance)
    start_dt = parse_iso_utc(grant.grant_start)
    end_dt = parse_iso_utc(grant.grant_end)
    if end_dt <= start_dt:
        raise AuditVaultError(
            "INVALID_GRANT_WINDOW",
            f"Grant {grant.grant_id} has non-positive window [{grant.grant_start}, {grant.grant_end})",
            {"grant_id": grant.grant_id},
        )
    return start_dt, end_dt


class ClearanceAclStore:
    """SQLite WAL repository for project-team clearance grants and pre-retrieval pruning."""

    def __init__(self, db: VaultWalDB) -> None:
        self.db = db
        with self.db.connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def upsert_grant(self, grant: ClearanceGrant) -> ClearanceGrant:
        validate_grant_window(grant)
        normalized = ClearanceGrant(
            grant_id=grant.grant_id,
            auditor_id=grant.auditor_id,
            role=grant.role,
            engagement_id=grant.engagement_id,
            max_clearance=grant.max_clearance.strip().upper(),
            grant_start=parse_iso_utc(grant.grant_start).isoformat().replace("+00:00", "Z"),
            grant_end=parse_iso_utc(grant.grant_end).isoformat().replace("+00:00", "Z"),
            revoked=bool(grant.revoked),
        )
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO clearance_grants
                    (grant_id, auditor_id, role, engagement_id, max_clearance, grant_start, grant_end, revoked)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(grant_id) DO UPDATE SET
                    auditor_id=excluded.auditor_id,
                    role=excluded.role,
                    engagement_id=excluded.engagement_id,
                    max_clearance=excluded.max_clearance,
                    grant_start=excluded.grant_start,
                    grant_end=excluded.grant_end,
                    revoked=excluded.revoked
                """,
                (
                    normalized.grant_id,
                    normalized.auditor_id,
                    normalized.role,
                    normalized.engagement_id,
                    normalized.max_clearance,
                    normalized.grant_start,
                    normalized.grant_end,
                    1 if normalized.revoked else 0,
                ),
            )
        return normalized

    def revoke_grant(self, grant_id: str) -> bool:
        with self.db.connect() as conn:
            cur = conn.execute(
                "UPDATE clearance_grants SET revoked = 1 WHERE grant_id = ?",
                (grant_id,),
            )
            return cur.rowcount > 0

    def list_grants(
        self,
        auditor_id: str | None = None,
        engagement_id: str | None = None,
    ) -> list[ClearanceGrant]:
        clauses: list[str] = []
        params: list[str] = []
        if auditor_id is not None:
            clauses.append("auditor_id = ?")
            params.append(auditor_id)
        if engagement_id is not None:
            clauses.append("engagement_id = ?")
            params.append(engagement_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT grant_id, auditor_id, role, engagement_id, max_clearance, "
            f"grant_start, grant_end, revoked FROM clearance_grants {where} "
            "ORDER BY grant_id ASC"
        )
        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            ClearanceGrant(
                grant_id=str(row["grant_id"]),
                auditor_id=str(row["auditor_id"]),
                role=str(row["role"]),
                engagement_id=str(row["engagement_id"]),
                max_clearance=str(row["max_clearance"]),
                grant_start=str(row["grant_start"]),
                grant_end=str(row["grant_end"]),
                revoked=bool(row["revoked"]),
            )
            for row in rows
        ]

    def active_grants_at(
        self,
        auditor_id: str,
        engagement_id: str,
        query_ts: str,
    ) -> list[ClearanceGrant]:
        """Return all non-revoked grants active at exact UTC query_ts under [start, end)."""
        query_dt = parse_iso_utc(query_ts)
        grants = self.list_grants(auditor_id=auditor_id, engagement_id=engagement_id)
        active: list[ClearanceGrant] = []
        for grant in grants:
            if grant.revoked:
                continue
            start_dt = parse_iso_utc(grant.grant_start)
            end_dt = parse_iso_utc(grant.grant_end)
            if is_in_half_open_window(query_dt, start_dt, end_dt):
                active.append(grant)
        return active

    def compute_acl_digest(self) -> str:
        """Compute deterministic SHA-256 fingerprint across all persisted grants."""
        all_grants = [g.to_dict() for g in self.list_grants()]
        return compute_stable_digest({"clearance_grants": all_grants})

    def prune_candidates(
        self,
        auditor_id: str,
        engagement_id: str,
        query_ts: str,
        candidates: Sequence[ClearanceCandidate],
    ) -> AclPruneSummary:
        """Pre-filter candidate workpapers strictly by project scope, half-open window, and clearance tier."""
        query_dt = parse_iso_utc(query_ts)
        normalized_ts = query_dt.isoformat().replace("+00:00", "Z")
        all_auditor_grants = self.list_grants(auditor_id=auditor_id, engagement_id=engagement_id)
        active = self.active_grants_at(auditor_id, engagement_id, normalized_ts)

        best_grant: ClearanceGrant | None = None
        if active:
            best_grant = max(active, key=lambda g: (g.rank(), g.grant_id))

        allowed_ids: list[str] = []
        denied: list[AclDecision] = []

        for cand in candidates:
            cand_rank = clearance_rank(cand.clearance_level)
            if cand.engagement_id != engagement_id:
                denied.append(
                    AclDecision(
                        revision_id=cand.revision_id,
                        workpaper_id=cand.workpaper_id,
                        engagement_id=cand.engagement_id,
                        clearance_level=cand.clearance_level,
                        allowed=False,
                        reason_code="ENGAGEMENT_SCOPE_MISMATCH",
                        matched_grant_id=None,
                    )
                )
                continue

            if best_grant is None:
                had_expired = any(
                    (not g.revoked) and query_dt >= parse_iso_utc(g.grant_end)
                    for g in all_auditor_grants
                )
                had_revoked = any(g.revoked for g in all_auditor_grants)
                if had_expired:
                    code = "GRANT_WINDOW_EXPIRED"
                elif had_revoked:
                    code = "GRANT_REVOKED"
                else:
                    code = "NO_ACTIVE_GRANT"
                denied.append(
                    AclDecision(
                        revision_id=cand.revision_id,
                        workpaper_id=cand.workpaper_id,
                        engagement_id=cand.engagement_id,
                        clearance_level=cand.clearance_level,
                        allowed=False,
                        reason_code=code,
                        matched_grant_id=None,
                    )
                )
                continue

            if cand_rank > best_grant.rank():
                denied.append(
                    AclDecision(
                        revision_id=cand.revision_id,
                        workpaper_id=cand.workpaper_id,
                        engagement_id=cand.engagement_id,
                        clearance_level=cand.clearance_level,
                        allowed=False,
                        reason_code="INSUFFICIENT_CLEARANCE_LEVEL",
                        matched_grant_id=best_grant.grant_id,
                    )
                )
                continue

            allowed_ids.append(cand.revision_id)

        return AclPruneSummary(
            auditor_id=auditor_id,
            engagement_id=engagement_id,
            query_ts=normalized_ts,
            acl_digest=self.compute_acl_digest(),
            active_grant_ids=tuple(g.grant_id for g in active),
            effective_max_clearance=best_grant.max_clearance if best_grant else None,
            allowed_revision_ids=tuple(allowed_ids),
            denied_decisions=tuple(denied),
        )
