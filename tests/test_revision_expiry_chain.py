"""Dedicated unit tests for M5 revision_expiry_chain (including , , )."""

from __future__ import annotations

import unittest

from audit_rag_vault.core import AuditVaultError, VaultWalDB, compute_stable_digest
from audit_rag_vault.revision_expiry_chain.contracts import WorkpaperRevisionRecord
from audit_rag_vault.revision_expiry_chain.service import RevisionExpiryChainService


class TestRevisionExpiryChain(unittest.TestCase):
    def setUp(self) -> None:
        self.db = VaultWalDB(":memory:")
        self.service = RevisionExpiryChainService(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def _make_rev(
        self,
        rev_id: str,
        wp_id: str = "WP-AR-101",
        status: str = "ACTIVE",
        supersedes: str | None = None,
        start: str = "2026-01-01T00:00:00Z",
        end: str = "2026-06-01T00:00:00Z",
        content: str = "底稿内容",
    ) -> WorkpaperRevisionRecord:
        return WorkpaperRevisionRecord(
            revision_id=rev_id,
            workpaper_id=wp_id,
            engagement_id="ENG-2026-FIN-01",
            title=f"底稿 {rev_id}",
            clearance_level="INTERNAL",
            status=status,
            supersedes_id=supersedes,
            effective_start=start,
            effective_end=end,
            content=content,
        )

    def test_detects_self_reference_and_multi_hop_supersedes_cycles(self) -> None:
        """Self-loop and 3-hop revision supersedes cycles are caught with explicit cycle path."""
        self_cycle = self.service.check_graph_cycles({"R-SELF": "R-SELF"})
        self.assertTrue(self_cycle.has_cycle)
        self.assertEqual(self_cycle.cycle_paths[0], ("R-SELF", "R-SELF"))

        three_hop = self.service.check_graph_cycles(
            {"R1": "R3", "R2": "R1", "R3": "R2", "R-CLEAN": None}
        )
        self.assertTrue(three_hop.has_cycle)
        self.assertGreaterEqual(len(three_hop.cycle_paths[0]), 4)

        with self.assertRaises(AuditVaultError) as ctx:
            self.service.register_revision(self._make_rev("R-LOOP", supersedes="R-LOOP"))
        self.assertEqual(ctx.exception.code, "REVISION_CYCLE_DETECTED")

    def test_blocks_overlapping_active_effective_windows_allows_abutting(self) -> None:
        """Overlapping active windows on same workpaper are rejected; abutting [t0,t1)+[t1,t2) pass."""
        self.service.register_revision(
            self._make_rev("R-V1", start="2026-01-01T00:00:00Z", end="2026-06-01T00:00:00Z")
        )
        # Abutting active window succeeds
        self.service.register_revision(
            self._make_rev("R-V2", start="2026-06-01T00:00:00Z", end="2026-12-01T00:00:00Z")
        )
        # Overlapping active window without superseding fails
        with self.assertRaises(AuditVaultError) as ctx:
            self.service.register_revision(
                self._make_rev("R-OVL", start="2026-05-01T00:00:00Z", end="2026-08-01T00:00:00Z")
            )
        self.assertEqual(ctx.exception.code, "REVISION_WINDOW_OVERLAP")

    def test_fingerprint_invalidates_on_revision_supersede_revoke_or_policy_change(self) -> None:
        """Cache fingerprint mutates immediately when a revision supersedes/revokes or policy changes."""
        policy_a = compute_stable_digest({"rrf_k": 60, "bm25_k1": 1.5})
        policy_b = compute_stable_digest({"rrf_k": 30, "bm25_k1": 1.2})

        self.service.register_revision(
            self._make_rev("R-V1", start="2026-01-01T00:00:00Z", end="2027-01-01T00:00:00Z", content="初稿 8%")
        )
        fp1 = self.service.cache_fingerprint(policy_a)

        # Policy hyperparameter change alters composite fingerprint
        fp_policy_changed = self.service.cache_fingerprint(policy_b)
        self.assertNotEqual(fp1.composite_key, fp_policy_changed.composite_key)

        # Superseding V1 with V2 alters lineage_digest and composite_key
        self.service.register_revision(
            self._make_rev(
                "R-V2",
                supersedes="R-V1",
                start="2026-06-01T00:00:00Z",
                end="2027-01-01T00:00:00Z",
                content="定稿 12.5%",
            )
        )
        fp2 = self.service.cache_fingerprint(policy_a)
        self.assertNotEqual(fp1.lineage_digest, fp2.lineage_digest)
        self.assertNotEqual(fp1.composite_key, fp2.composite_key)

        # Revoking V2 changes fingerprint again
        self.assertTrue(self.service.revoke_revision("R-V2"))
        fp3 = self.service.cache_fingerprint(policy_a)
        self.assertNotEqual(fp2.composite_key, fp3.composite_key)

    def test_auto_supersede_marks_old_revision_superseded_and_clips_window(self) -> None:
        self.service.register_revision(
            self._make_rev("R-V1", start="2026-01-01T00:00:00Z", end="2027-01-01T00:00:00Z")
        )
        self.service.register_revision(
            self._make_rev(
                "R-V2",
                supersedes="R-V1",
                start="2026-06-01T00:00:00Z",
                end="2027-01-01T00:00:00Z",
            )
        )
        old = self.service.get_revision("R-V1")
        self.assertIsNotNone(old)
        assert old is not None
        self.assertEqual(old.status, "SUPERSEDED")
        self.assertEqual(old.effective_end, "2026-06-01T00:00:00Z")

    def test_resolve_active_at_excludes_superseded_revoked_and_out_of_window(self) -> None:
        self.service.register_revision(
            self._make_rev("R-ACT", wp_id="WP-1", start="2026-06-01T00:00:00Z", end="2026-12-01T00:00:00Z")
        )
        self.service.register_revision(
            self._make_rev("R-SUP", wp_id="WP-2", status="SUPERSEDED", start="2026-01-01T00:00:00Z", end="2026-12-01T00:00:00Z")
        )
        self.service.register_revision(
            self._make_rev("R-REV", wp_id="WP-3", status="REVOKED", start="2026-01-01T00:00:00Z", end="2026-12-01T00:00:00Z")
        )
        self.service.register_revision(
            self._make_rev("R-FUT", wp_id="WP-4", status="ACTIVE", start="2026-11-01T00:00:00Z", end="2027-01-01T00:00:00Z")
        )
        res = self.service.resolve_active_at("2026-08-15T00:00:00Z")
        self.assertEqual(res.active_revision_ids, ("R-ACT",))
        self.assertEqual(res.excluded_reasons["R-SUP"], "REVISION_SUPERSEDED")
        self.assertEqual(res.excluded_reasons["R-REV"], "REVISION_REVOKED")
        self.assertEqual(res.excluded_reasons["R-FUT"], "REVISION_OUT_OF_EFFECTIVE_WINDOW")

    def test_invalid_status_or_non_positive_window_rejected(self) -> None:
        with self.assertRaises(AuditVaultError) as ctx1:
            self.service.register_revision(self._make_rev("R-BAD-ST", status="ARCHIVED"))
        self.assertEqual(ctx1.exception.code, "INVALID_REVISION_STATUS")

        with self.assertRaises(AuditVaultError) as ctx2:
            self.service.register_revision(
                self._make_rev("R-BAD-WIN", start="2026-08-01T00:00:00Z", end="2026-07-01T00:00:00Z")
            )
        self.assertEqual(ctx2.exception.code, "INVALID_EFFECTIVE_WINDOW")


if __name__ == "__main__":
    unittest.main()
