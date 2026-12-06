"""Revision supersedes cycle detector, effective-window overlap guard, and cache invalidator."""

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
    VALID_REVISION_STATUSES,
    CacheFingerprint,
    CycleCheckReport,
    EffectiveOverlapConflict,
    RevisionFilterResult,
    WorkpaperRevisionRecord,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workpaper_revisions (
    revision_id TEXT PRIMARY KEY,
    workpaper_id TEXT NOT NULL,
    engagement_id TEXT NOT NULL,
    title TEXT NOT NULL,
    clearance_level TEXT NOT NULL,
    status TEXT NOT NULL,
    supersedes_id TEXT,
    effective_start TEXT NOT NULL,
    effective_end TEXT NOT NULL,
    content TEXT NOT NULL,
    historical_exposure_rank INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_revisions_wp_status
    ON workpaper_revisions (workpaper_id, status);
"""


def detect_supersedes_cycles(edges: dict[str, str | None]) -> CycleCheckReport:
    """Detect self-references and multi-hop cycles in revision -> supersedes_id links."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    path: list[str] = []
    cycles: list[tuple[str, ...]] = []
    seen_canonical: set[tuple[str, ...]] = set()

    def dfs(node: str) -> None:
        state[node] = 1
        path.append(node)
        nxt = edges.get(node)
        if nxt is not None:
            if nxt == node:
                cyc = (node, node)
                if cyc not in seen_canonical:
                    seen_canonical.add(cyc)
                    cycles.append(cyc)
            elif nxt in edges:
                nxt_state = state.get(nxt, 0)
                if nxt_state == 1:
                    start_idx = path.index(nxt)
                    cyc = tuple(path[start_idx:] + [nxt])
                    min_idx = min(range(len(cyc) - 1), key=lambda k: cyc[k])
                    canon = cyc[min_idx:-1] + cyc[:min_idx] + (cyc[min_idx],)
                    if canon not in seen_canonical:
                        seen_canonical.add(canon)
                        cycles.append(cyc)
                elif nxt_state == 0:
                    dfs(nxt)
        path.pop()
        state[node] = 2

    for node in sorted(edges):
        if state.get(node, 0) == 0:
            dfs(node)

    return CycleCheckReport(has_cycle=bool(cycles), cycle_paths=tuple(cycles))


def detect_effective_overlaps(
    revisions: Sequence[WorkpaperRevisionRecord],
) -> list[EffectiveOverlapConflict]:
    """Detect overlapping half-open [effective_start, effective_end) active windows per workpaper.

    Abutting windows [t0, t1) and [t1, t2) are strictly non-overlapping and allowed.
    """
    by_wp: dict[str, list[tuple[dt.datetime, dt.datetime, str]]] = {}
    for rev in revisions:
        if rev.status != "ACTIVE":
            continue
        start_dt = parse_iso_utc(rev.effective_start)
        end_dt = parse_iso_utc(rev.effective_end)
        by_wp.setdefault(rev.workpaper_id, []).append((start_dt, end_dt, rev.revision_id))

    conflicts: list[EffectiveOverlapConflict] = []
    for wp_id, intervals in sorted(by_wp.items()):
        intervals.sort(key=lambda item: (item[0], item[1], item[2]))
        for i in range(len(intervals)):
            s1, e1, r1 = intervals[i]
            for j in range(i + 1, len(intervals)):
                s2, e2, r2 = intervals[j]
                if s2 >= e1:
                    break
                ov_start = max(s1, s2)
                ov_end = min(e1, e2)
                if ov_start < ov_end:
                    conflicts.append(
                        EffectiveOverlapConflict(
                            workpaper_id=wp_id,
                            revision_a=r1,
                            revision_b=r2,
                            overlap_start=ov_start.isoformat().replace("+00:00", "Z"),
                            overlap_end=ov_end.isoformat().replace("+00:00", "Z"),
                        )
                    )
    return conflicts


def build_cache_fingerprint(
    code_version: str,
    policy_digest: str,
    lineage_digest: str,
) -> CacheFingerprint:
    """Construct cache invalidation fingerprint from code version, policy hash, and revision lineage."""
    composite = compute_stable_digest(
        {
            "code_version": code_version,
            "policy_digest": policy_digest,
            "lineage_digest": lineage_digest,
        }
    )
    return CacheFingerprint(
        code_version=code_version,
        policy_digest=policy_digest,
        lineage_digest=lineage_digest,
        composite_key=composite,
    )


class RevisionLineageStore:
    """SQLite WAL store enforcing cycle-free supersedes chains and non-overlapping active windows."""

    def __init__(self, db: VaultWalDB) -> None:
        self.db = db
        with self.db.connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def _validate_record_shape(self, rec: WorkpaperRevisionRecord) -> WorkpaperRevisionRecord:
        status = rec.status.strip().upper()
        if status not in VALID_REVISION_STATUSES:
            raise AuditVaultError("INVALID_REVISION_STATUS", f"Unknown status: {rec.status}")
        start_dt = parse_iso_utc(rec.effective_start)
        end_dt = parse_iso_utc(rec.effective_end)
        if end_dt <= start_dt:
            raise AuditVaultError(
                "INVALID_EFFECTIVE_WINDOW",
                f"Revision {rec.revision_id} has non-positive effective window",
                {"revision_id": rec.revision_id},
            )
        return WorkpaperRevisionRecord(
            revision_id=rec.revision_id,
            workpaper_id=rec.workpaper_id,
            engagement_id=rec.engagement_id,
            title=rec.title,
            clearance_level=rec.clearance_level.strip().upper(),
            status=status,
            supersedes_id=rec.supersedes_id,
            effective_start=start_dt.isoformat().replace("+00:00", "Z"),
            effective_end=end_dt.isoformat().replace("+00:00", "Z"),
            content=rec.content,
            historical_exposure_rank=int(rec.historical_exposure_rank),
        )

    def list_revisions(self, workpaper_id: str | None = None) -> list[WorkpaperRevisionRecord]:
        sql = (
            "SELECT revision_id, workpaper_id, engagement_id, title, clearance_level, status, "
            "supersedes_id, effective_start, effective_end, content, historical_exposure_rank "
            "FROM workpaper_revisions"
        )
        params: list[str] = []
        if workpaper_id is not None:
            sql += " WHERE workpaper_id = ?"
            params.append(workpaper_id)
        sql += " ORDER BY revision_id ASC"
        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            WorkpaperRevisionRecord(
                revision_id=str(r["revision_id"]),
                workpaper_id=str(r["workpaper_id"]),
                engagement_id=str(r["engagement_id"]),
                title=str(r["title"]),
                clearance_level=str(r["clearance_level"]),
                status=str(r["status"]),
                supersedes_id=str(r["supersedes_id"]) if r["supersedes_id"] is not None else None,
                effective_start=str(r["effective_start"]),
                effective_end=str(r["effective_end"]),
                content=str(r["content"]),
                historical_exposure_rank=int(r["historical_exposure_rank"]),
            )
            for r in rows
        ]

    def get_revision(self, revision_id: str) -> WorkpaperRevisionRecord | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT revision_id, workpaper_id, engagement_id, title, clearance_level, status, "
                "supersedes_id, effective_start, effective_end, content, historical_exposure_rank "
                "FROM workpaper_revisions WHERE revision_id = ?",
                (revision_id,),
            ).fetchone()
        if row is None:
            return None
        return WorkpaperRevisionRecord(
            revision_id=str(row["revision_id"]),
            workpaper_id=str(row["workpaper_id"]),
            engagement_id=str(row["engagement_id"]),
            title=str(row["title"]),
            clearance_level=str(row["clearance_level"]),
            status=str(row["status"]),
            supersedes_id=str(row["supersedes_id"]) if row["supersedes_id"] is not None else None,
            effective_start=str(row["effective_start"]),
            effective_end=str(row["effective_end"]),
            content=str(row["content"]),
            historical_exposure_rank=int(row["historical_exposure_rank"]),
        )

    def _validate_supersedes_target(
        self,
        normalized: WorkpaperRevisionRecord,
    ) -> WorkpaperRevisionRecord | None:
        """Reject replacement registrations whose supersedes target is dangling or out of scope.

        A replacement link must point at an existing revision inside the SAME project group
        (``engagement_id``) and the SAME workpaper lineage (``workpaper_id``).  Otherwise the
        auto-supersede update would silently rewrite another group's current version or create
        an untraceable dangling chain.  A self-reference (``supersedes_id == revision_id``) is
        deferred to DFS cycle detection so ``REVISION_CYCLE_DETECTED`` remains the authoritative
        verdict for self-loops.
        """
        if not normalized.supersedes_id:
            return None
        target = self.get_revision(normalized.supersedes_id)
        if target is None:
            if normalized.supersedes_id == normalized.revision_id:
                return None
            raise AuditVaultError(
                "SUPERSEDE_TARGET_NOT_FOUND",
                f"替代登记被拒收：被替代底稿修订 {normalized.supersedes_id} 不存在，"
                "无法建立合法替代链。",
                {
                    "revision_id": normalized.revision_id,
                    "supersedes_id": normalized.supersedes_id,
                },
            )
        if target.engagement_id != normalized.engagement_id:
            raise AuditVaultError(
                "SUPERSEDE_ENGAGEMENT_SCOPE_MISMATCH",
                f"替代登记被拒收：被替代底稿 {target.revision_id} 属于项目组 "
                f"{target.engagement_id}，与登记项目组 {normalized.engagement_id} 不一致，"
                "禁止跨项目组替代或改写别组现行版本。",
                {
                    "revision_id": normalized.revision_id,
                    "supersedes_id": target.revision_id,
                    "target_engagement_id": target.engagement_id,
                    "requested_engagement_id": normalized.engagement_id,
                },
            )
        if target.workpaper_id != normalized.workpaper_id:
            raise AuditVaultError(
                "SUPERSEDE_WORKPAPER_MISMATCH",
                f"替代登记被拒收：被替代底稿 {target.revision_id} 属于底稿 "
                f"{target.workpaper_id}，与登记底稿 {normalized.workpaper_id} 不一致，"
                "替代链必须落在同一底稿修订线内。",
                {
                    "revision_id": normalized.revision_id,
                    "supersedes_id": target.revision_id,
                    "target_workpaper_id": target.workpaper_id,
                    "requested_workpaper_id": normalized.workpaper_id,
                },
            )
        return target

    def upsert_revision(
        self,
        record: WorkpaperRevisionRecord,
        auto_supersede_target: bool = True,
    ) -> WorkpaperRevisionRecord:
        """Persist a workpaper revision after enforcing cycle-free supersedes and non-overlapping windows."""
        normalized = self._validate_record_shape(record)
        self._validate_supersedes_target(normalized)
        existing = self.list_revisions()
        simulated: dict[str, WorkpaperRevisionRecord] = {r.revision_id: r for r in existing}

        if auto_supersede_target and normalized.supersedes_id and normalized.supersedes_id in simulated:
            target = simulated[normalized.supersedes_id]
            new_start = parse_iso_utc(normalized.effective_start)
            old_start = parse_iso_utc(target.effective_start)
            old_end = parse_iso_utc(target.effective_end)
            clipped_end = min(old_end, new_start) if new_start > old_start else old_end
            simulated[target.revision_id] = WorkpaperRevisionRecord(
                revision_id=target.revision_id,
                workpaper_id=target.workpaper_id,
                engagement_id=target.engagement_id,
                title=target.title,
                clearance_level=target.clearance_level,
                status="SUPERSEDED",
                supersedes_id=target.supersedes_id,
                effective_start=target.effective_start,
                effective_end=clipped_end.isoformat().replace("+00:00", "Z"),
                content=target.content,
                historical_exposure_rank=target.historical_exposure_rank,
            )

        simulated[normalized.revision_id] = normalized
        edges = {rid: r.supersedes_id for rid, r in simulated.items()}
        cycle_report = detect_supersedes_cycles(edges)
        if cycle_report.has_cycle:
            raise AuditVaultError(
                "REVISION_CYCLE_DETECTED",
                f"Revision supersedes graph contains cycle: {' -> '.join(cycle_report.cycle_paths[0])}",
                cycle_report.to_dict(),
            )

        overlaps = detect_effective_overlaps(list(simulated.values()))
        if overlaps:
            first = overlaps[0]
            raise AuditVaultError(
                "REVISION_WINDOW_OVERLAP",
                f"Active effective window overlap on {first.workpaper_id}: "
                f"{first.revision_a} vs {first.revision_b}",
                {"conflicts": [c.to_dict() for c in overlaps]},
            )

        with self.db.connect() as conn:
            if auto_supersede_target and normalized.supersedes_id and normalized.supersedes_id in simulated:
                sup = simulated[normalized.supersedes_id]
                conn.execute(
                    "UPDATE workpaper_revisions SET status = ?, effective_end = ? WHERE revision_id = ?",
                    (sup.status, sup.effective_end, sup.revision_id),
                )
            conn.execute(
                """
                INSERT INTO workpaper_revisions
                    (revision_id, workpaper_id, engagement_id, title, clearance_level, status,
                     supersedes_id, effective_start, effective_end, content, historical_exposure_rank)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(revision_id) DO UPDATE SET
                    workpaper_id=excluded.workpaper_id,
                    engagement_id=excluded.engagement_id,
                    title=excluded.title,
                    clearance_level=excluded.clearance_level,
                    status=excluded.status,
                    supersedes_id=excluded.supersedes_id,
                    effective_start=excluded.effective_start,
                    effective_end=excluded.effective_end,
                    content=excluded.content,
                    historical_exposure_rank=excluded.historical_exposure_rank
                """,
                (
                    normalized.revision_id,
                    normalized.workpaper_id,
                    normalized.engagement_id,
                    normalized.title,
                    normalized.clearance_level,
                    normalized.status,
                    normalized.supersedes_id,
                    normalized.effective_start,
                    normalized.effective_end,
                    normalized.content,
                    normalized.historical_exposure_rank,
                ),
            )
        return normalized

    def revoke_revision(self, revision_id: str) -> bool:
        with self.db.connect() as conn:
            cur = conn.execute(
                "UPDATE workpaper_revisions SET status = 'REVOKED' WHERE revision_id = ?",
                (revision_id,),
            )
            return cur.rowcount > 0

    def compute_lineage_digest(self) -> str:
        """Deterministic SHA-256 digest over all persisted workpaper revisions and their statuses."""
        rows = [
            {
                "revision_id": r.revision_id,
                "workpaper_id": r.workpaper_id,
                "status": r.status,
                "supersedes_id": r.supersedes_id,
                "effective_start": r.effective_start,
                "effective_end": r.effective_end,
                "clearance_level": r.clearance_level,
                "content_hash": compute_stable_digest(r.content),
            }
            for r in self.list_revisions()
        ]
        return compute_stable_digest({"revisions": rows})

    def resolve_active_at(self, query_ts: str) -> RevisionFilterResult:
        """Partition revisions at UTC query_ts into active vs excluded (superseded/revoked/window)."""
        query_dt = parse_iso_utc(query_ts)
        norm_ts = query_dt.isoformat().replace("+00:00", "Z")
        revisions = self.list_revisions()
        active_ids: list[str] = []
        excluded: dict[str, str] = {}

        for rev in revisions:
            if rev.status == "SUPERSEDED":
                excluded[rev.revision_id] = "REVISION_SUPERSEDED"
                continue
            if rev.status == "REVOKED":
                excluded[rev.revision_id] = "REVISION_REVOKED"
                continue
            if rev.status == "DRAFT":
                excluded[rev.revision_id] = "REVISION_DRAFT_UNPUBLISHED"
                continue
            start_dt = parse_iso_utc(rev.effective_start)
            end_dt = parse_iso_utc(rev.effective_end)
            if not (start_dt <= query_dt < end_dt):
                excluded[rev.revision_id] = "REVISION_OUT_OF_EFFECTIVE_WINDOW"
                continue
            active_ids.append(rev.revision_id)

        return RevisionFilterResult(
            query_ts=norm_ts,
            lineage_digest=self.compute_lineage_digest(),
            active_revision_ids=tuple(active_ids),
            excluded_reasons=excluded,
        )
