"""Dedicated unit tests for M3 clearance_acl_gate (including )."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from audit_rag_vault.clearance_acl_gate.contracts import ClearanceCandidate, ClearanceGrant
from audit_rag_vault.clearance_acl_gate.service import ClearanceAclGateService
from audit_rag_vault.core import AuditVaultError, VaultWalDB


class TestClearanceAclGate(unittest.TestCase):
    def setUp(self) -> None:
        self.db = VaultWalDB(":memory:")
        self.service = ClearanceAclGateService(self.db)
        self.service.register_grant(
            ClearanceGrant(
                grant_id="G-LIN-H1",
                auditor_id="auditor_lin",
                role="SENIOR_AUDITOR",
                engagement_id="ENG-2026-FIN-01",
                max_clearance="CONFIDENTIAL",
                grant_start="2026-01-01T00:00:00Z",
                grant_end="2026-07-01T00:00:00Z",
            )
        )
        self.service.register_grant(
            ClearanceGrant(
                grant_id="G-LIN-H2",
                auditor_id="auditor_lin",
                role="SENIOR_AUDITOR",
                engagement_id="ENG-2026-FIN-01",
                max_clearance="CONFIDENTIAL",
                grant_start="2026-07-01T00:00:00Z",
                grant_end="2026-12-31T00:00:00Z",
            )
        )
        self.service.register_grant(
            ClearanceGrant(
                grant_id="G-WU-INTERN",
                auditor_id="intern_wu",
                role="AUDIT_INTERN",
                engagement_id="ENG-2026-FIN-01",
                max_clearance="INTERNAL",
                grant_start="2026-06-01T00:00:00Z",
                grant_end="2026-09-01T00:00:00Z",
            )
        )

    def tearDown(self) -> None:
        self.db.close()

    def test_half_open_window_boundary_excludes_exact_grant_end(self) -> None:
        """[grant_start, grant_end) includes grant_start and strictly denies exact grant_end."""
        cand = ClearanceCandidate("REV-1", "WP-1", "ENG-2026-FIN-01", "INTERNAL")
        at_start = self.service.authorize_candidates(
            "intern_wu", "ENG-2026-FIN-01", "2026-06-01T00:00:00Z", [cand]
        )
        self.assertEqual(at_start.allowed_revision_ids, ("REV-1",))

        at_end = self.service.authorize_candidates(
            "intern_wu", "ENG-2026-FIN-01", "2026-09-01T00:00:00Z", [cand]
        )
        self.assertEqual(at_end.allowed_revision_ids, ())
        self.assertEqual(at_end.denied_decisions[0].reason_code, "GRANT_WINDOW_EXPIRED")

    def test_abutting_grant_windows_match_exactly_one_grant_at_seam(self) -> None:
        """Abutting [Jan1, Jul1) and [Jul1, Dec31) activate only H2 at exact Jul1 seam."""
        active = self.service.active_grants_at("auditor_lin", "ENG-2026-FIN-01", "2026-07-01T00:00:00Z")
        self.assertEqual([g.grant_id for g in active], ["G-LIN-H2"])

    def test_clearance_hierarchy_and_engagement_isolation(self) -> None:
        candidates = [
            ClearanceCandidate("REV-PUB", "WP-PUB", "ENG-2026-FIN-01", "PUBLIC"),
            ClearanceCandidate("REV-INT", "WP-INT", "ENG-2026-FIN-01", "INTERNAL"),
            ClearanceCandidate("REV-CONF", "WP-CONF", "ENG-2026-FIN-01", "CONFIDENTIAL"),
            ClearanceCandidate("REV-CORE", "WP-CORE", "ENG-2026-FIN-01", "CORE_WORKPAPER"),
            ClearanceCandidate("REV-OTHER", "WP-OTHER", "ENG-2026-PROC-02", "PUBLIC"),
        ]
        summary = self.service.authorize_candidates(
            "auditor_lin", "ENG-2026-FIN-01", "2026-08-01T00:00:00Z", candidates
        )
        self.assertEqual(set(summary.allowed_revision_ids), {"REV-PUB", "REV-INT", "REV-CONF"})
        denied_map = {d.revision_id: d.reason_code for d in summary.denied_decisions}
        self.assertEqual(denied_map["REV-CORE"], "INSUFFICIENT_CLEARANCE_LEVEL")
        self.assertEqual(denied_map["REV-OTHER"], "ENGAGEMENT_SCOPE_MISMATCH")

    def test_grant_revocation_updates_acl_digest_and_blocks_access(self) -> None:
        before_digest = self.service.acl_digest()
        self.assertTrue(self.service.revoke_grant("G-WU-INTERN"))
        after_digest = self.service.acl_digest()
        self.assertNotEqual(before_digest, after_digest)
        cand = ClearanceCandidate("REV-1", "WP-1", "ENG-2026-FIN-01", "INTERNAL")
        res = self.service.authorize_candidates(
            "intern_wu", "ENG-2026-FIN-01", "2026-07-15T00:00:00Z", [cand]
        )
        self.assertEqual(res.allowed_revision_ids, ())
        self.assertEqual(res.denied_decisions[0].reason_code, "GRANT_REVOKED")

    def test_invalid_non_positive_grant_window_rejected(self) -> None:
        with self.assertRaises(AuditVaultError) as ctx:
            self.service.register_grant(
                ClearanceGrant(
                    grant_id="G-BAD",
                    auditor_id="intern_wu",
                    role="AUDIT_INTERN",
                    engagement_id="ENG-2026-FIN-01",
                    max_clearance="INTERNAL",
                    grant_start="2026-09-01T00:00:00Z",
                    grant_end="2026-09-01T00:00:00Z",
                )
            )
        self.assertEqual(ctx.exception.code, "INVALID_GRANT_WINDOW")

    def test_sqlite_wal_persistence_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "acl_wal.sqlite3"
            db1 = VaultWalDB(db_path)
            svc1 = ClearanceAclGateService(db1)
            svc1.register_grant(
                ClearanceGrant(
                    grant_id="G-PERSIST",
                    auditor_id="partner_zhao",
                    role="PARTNER",
                    engagement_id="ENG-2026-FIN-01",
                    max_clearance="CORE_WORKPAPER",
                    grant_start="2026-01-01T00:00:00Z",
                    grant_end="2027-01-01T00:00:00Z",
                )
            )
            self.assertEqual(db1.journal_mode(), "wal")
            db1.close()

            db2 = VaultWalDB(db_path)
            svc2 = ClearanceAclGateService(db2)
            loaded = svc2.list_grants(auditor_id="partner_zhao")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].grant_id, "G-PERSIST")
            db2.close()


if __name__ == "__main__":
    unittest.main()
