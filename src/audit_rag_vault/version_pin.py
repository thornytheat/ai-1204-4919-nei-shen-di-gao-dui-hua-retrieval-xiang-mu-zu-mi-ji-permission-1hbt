"""Query-scoped version pin: one revision-chain + authorization snapshot per inquiry.

A single audit inquiry runs through M4 retrieval, M6 verification, and M7 ledger write.  Without
an explicit fence each stage re-reads the SQLite WAL store, so a concurrent revocation or grant
withdrawal between stages could make the ledger cite a workpaper that is already invalid at write
time (TOCTOU).  :class:`VersionPin` captures the exact chain digests, active revision set, active
grant set, and authorized revision set at inquiry start; the same pin is threaded through every
stage.  :func:`check_pin_fresh` re-reads the current state immediately before the ledger commit
and reports any drift; :func:`assert_pin_fresh` turns drift into ``QUERY_VERSION_PIN_DRIFT`` so the
inquiry is aborted and nothing is written to the compliance ledger.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from audit_rag_vault.clearance_acl_gate.contracts import ClearanceCandidate
from audit_rag_vault.core import AuditVaultError, compute_stable_digest, parse_iso_utc

if TYPE_CHECKING:
    from audit_rag_vault.clearance_acl_gate.service import ClearanceAclGateService
    from audit_rag_vault.revision_expiry_chain.contracts import WorkpaperRevisionRecord
    from audit_rag_vault.revision_expiry_chain.service import RevisionExpiryChainService


@dataclasses.dataclass(frozen=True)
class VersionPin:
    """Immutable version fence shared by retrieval, verification, and ledger for one inquiry."""

    pin_id: str
    auditor_id: str
    engagement_id: str
    query_ts: str
    lineage_digest: str
    acl_digest: str
    pin_digest: str
    active_revision_ids: tuple[str, ...]
    active_grant_ids: tuple[str, ...]
    allowed_revision_ids: tuple[str, ...]
    revision_records: tuple["WorkpaperRevisionRecord", ...] = dataclasses.field(
        default=(), compare=False, repr=False
    )
    revision_contents: dict[str, str] = dataclasses.field(
        default_factory=dict, compare=False, repr=False
    )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable pin descriptor (full revision contents stay in pipeline memory)."""
        return {
            "pin_id": self.pin_id,
            "auditor_id": self.auditor_id,
            "engagement_id": self.engagement_id,
            "query_ts": self.query_ts,
            "lineage_digest": self.lineage_digest,
            "acl_digest": self.acl_digest,
            "pin_digest": self.pin_digest,
            "active_revision_ids": list(self.active_revision_ids),
            "active_grant_ids": list(self.active_grant_ids),
            "allowed_revision_ids": list(self.allowed_revision_ids),
            "revision_content_digests": {
                rid: compute_stable_digest(content)
                for rid, content in sorted(self.revision_contents.items())
            },
        }


@dataclasses.dataclass(frozen=True)
class PinFreshnessReport:
    """Result of re-validating a pin against the current revision chain and ACL state."""

    pin_id: str
    fresh: bool
    expected_lineage_digest: str
    current_lineage_digest: str
    expected_acl_digest: str
    current_acl_digest: str
    lineage_changed: bool
    acl_changed: bool
    invalidated_revision_ids: tuple[str, ...]
    lost_grant_ids: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pin_id": self.pin_id,
            "fresh": self.fresh,
            "expected_lineage_digest": self.expected_lineage_digest,
            "current_lineage_digest": self.current_lineage_digest,
            "expected_acl_digest": self.expected_acl_digest,
            "current_acl_digest": self.current_acl_digest,
            "lineage_changed": self.lineage_changed,
            "acl_changed": self.acl_changed,
            "invalidated_revision_ids": list(self.invalidated_revision_ids),
            "lost_grant_ids": list(self.lost_grant_ids),
            "reasons": list(self.reasons),
        }


def capture_version_pin(
    revision_service: "RevisionExpiryChainService",
    acl_service: "ClearanceAclGateService",
    auditor_id: str,
    engagement_id: str,
    query_ts: str,
) -> VersionPin:
    """Capture one consistent chain/authorization snapshot for an inquiry at ``query_ts``."""
    norm_ts = parse_iso_utc(query_ts).isoformat().replace("+00:00", "Z")
    records = tuple(revision_service.list_revisions())
    rev_filter = revision_service.resolve_active_at(norm_ts)
    candidates = [
        ClearanceCandidate(
            revision_id=r.revision_id,
            workpaper_id=r.workpaper_id,
            engagement_id=r.engagement_id,
            clearance_level=r.clearance_level,
        )
        for r in records
    ]
    acl_summary = acl_service.authorize_candidates(
        auditor_id=auditor_id,
        engagement_id=engagement_id,
        query_ts=norm_ts,
        candidates=candidates,
    )
    lineage_digest = rev_filter.lineage_digest
    acl_digest = acl_summary.acl_digest
    pin_core = {
        "auditor_id": auditor_id,
        "engagement_id": engagement_id,
        "query_ts": norm_ts,
        "lineage_digest": lineage_digest,
        "acl_digest": acl_digest,
        "active_revision_ids": list(rev_filter.active_revision_ids),
        "active_grant_ids": list(acl_summary.active_grant_ids),
        "allowed_revision_ids": list(acl_summary.allowed_revision_ids),
    }
    pin_digest = compute_stable_digest(pin_core)
    return VersionPin(
        pin_id=f"PIN-{pin_digest[:16].upper()}",
        auditor_id=auditor_id,
        engagement_id=engagement_id,
        query_ts=norm_ts,
        lineage_digest=lineage_digest,
        acl_digest=acl_digest,
        pin_digest=pin_digest,
        active_revision_ids=tuple(rev_filter.active_revision_ids),
        active_grant_ids=tuple(acl_summary.active_grant_ids),
        allowed_revision_ids=tuple(acl_summary.allowed_revision_ids),
        revision_records=records,
        revision_contents={r.revision_id: r.content for r in records},
    )


def check_pin_fresh(
    pin: VersionPin,
    revision_service: "RevisionExpiryChainService",
    acl_service: "ClearanceAclGateService",
) -> PinFreshnessReport:
    """Compare a captured pin with the current committed chain and authorization state."""
    current_filter = revision_service.resolve_active_at(pin.query_ts)
    current_lineage = revision_service.lineage_digest()
    current_acl = acl_service.acl_digest()
    current_grants = acl_service.active_grants_at(
        pin.auditor_id, pin.engagement_id, pin.query_ts
    )
    current_grant_ids = tuple(sorted(g.grant_id for g in current_grants))
    current_active = set(current_filter.active_revision_ids)

    invalidated = tuple(sorted(set(pin.active_revision_ids) - current_active))
    lost_grants = tuple(sorted(set(pin.active_grant_ids) - set(current_grant_ids)))
    lineage_changed = current_lineage != pin.lineage_digest
    acl_changed = current_acl != pin.acl_digest

    reasons: list[str] = []
    if lineage_changed:
        reasons.append("LINEAGE_DIGEST_CHANGED")
    if acl_changed:
        reasons.append("ACL_DIGEST_CHANGED")
    reasons.extend(f"REVISION_NO_LONGER_ACTIVE:{rid}" for rid in invalidated)
    reasons.extend(f"GRANT_NO_LONGER_ACTIVE:{gid}" for gid in lost_grants)

    return PinFreshnessReport(
        pin_id=pin.pin_id,
        fresh=not reasons,
        expected_lineage_digest=pin.lineage_digest,
        current_lineage_digest=current_lineage,
        expected_acl_digest=pin.acl_digest,
        current_acl_digest=current_acl,
        lineage_changed=lineage_changed,
        acl_changed=acl_changed,
        invalidated_revision_ids=invalidated,
        lost_grant_ids=lost_grants,
        reasons=tuple(reasons),
    )


def assert_pin_fresh(
    pin: VersionPin,
    revision_service: "RevisionExpiryChainService",
    acl_service: "ClearanceAclGateService",
) -> PinFreshnessReport:
    """Return the freshness report or raise ``QUERY_VERSION_PIN_DRIFT`` before ledger commit."""
    report = check_pin_fresh(pin, revision_service, acl_service)
    if not report.fresh:
        raise AuditVaultError(
            "QUERY_VERSION_PIN_DRIFT",
            "同一次问询的版本钉在台账写入前发现修订链或授权已变更，"
            "为避免引用写入时已失效的底稿，本次问询拒绝落盘，请基于最新版本重新发起。",
            report.to_dict(),
        )
    return report
