"""Public service facade for ACL/revision pre-filtered BM25 + semantic RRF retrieval."""

from __future__ import annotations

from typing import Sequence

from audit_rag_vault.clearance_acl_gate.contracts import ClearanceCandidate
from audit_rag_vault.clearance_acl_gate.service import ClearanceAclGateService
from audit_rag_vault.core import compute_stable_digest
from audit_rag_vault.revision_expiry_chain.service import RevisionExpiryChainService
from audit_rag_vault.version_pin import VersionPin
from audit_rag_vault.workpaper_chunk_indexer.contracts import IndexedChunk
from audit_rag_vault.workpaper_chunk_indexer.service import WorkpaperChunkIndexerService

from .contracts import RetrievalConfig, RetrievalHit, RetrievalResponse
from .rrf_ranker import (
    DigestInvalidatedLruCache,
    compute_bm25_scores,
    compute_semantic_scores,
    fuse_rrf_with_ips,
)


class DualEvidenceRetrieverService:
    """Executes zero-leakage ACL & revision pre-filtering followed by BM25 + vector RRF retrieval."""

    def __init__(
        self,
        acl_service: ClearanceAclGateService,
        revision_service: RevisionExpiryChainService,
        indexer_service: WorkpaperChunkIndexerService | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.acl_service = acl_service
        self.revision_service = revision_service
        self.indexer_service = indexer_service or WorkpaperChunkIndexerService()
        self.config = config or RetrievalConfig()
        self.config.validate()
        self._cache = DigestInvalidatedLruCache(max_entries=self.config.cache_max_entries)

    def config_digest(self) -> str:
        return compute_stable_digest(self.config.to_dict())

    def update_config(self, new_config: RetrievalConfig) -> None:
        """Update retrieval parameters; subsequent cache keys change automatically."""
        new_config.validate()
        self.config = new_config

    def cache_stats(self) -> dict[str, int]:
        return {
            "entries": self._cache.size(),
            "hits": self._cache.hits,
            "misses": self._cache.misses,
        }

    def retrieve(
        self,
        query_text: str,
        auditor_id: str,
        engagement_id: str,
        query_ts: str,
        indexed_chunks: Sequence[IndexedChunk],
        *,
        lexical_scale_multiplier: float = 1.0,
        semantic_scale_multiplier: float = 1.0,
        bypass_cache: bool = False,
        version_pin: VersionPin | None = None,
    ) -> RetrievalResponse:
        """Pre-filter unauthorized & superseded revisions, then run BM25 + semantic RRF fusion.

        When a :class:`VersionPin` is supplied the active revision set, ACL-allowed set, query
        timestamp, and both digests are taken from that single inquiry snapshot so retrieval lands
        on the same revision chain and authorization as verification and the ledger.
        """
        unique_candidates: dict[str, ClearanceCandidate] = {}
        for chunk in indexed_chunks:
            if chunk.revision_id not in unique_candidates:
                unique_candidates[chunk.revision_id] = ClearanceCandidate(
                    revision_id=chunk.revision_id,
                    workpaper_id=chunk.workpaper_id,
                    engagement_id=chunk.engagement_id,
                    clearance_level=chunk.clearance_level,
                )

        if version_pin is not None:
            rev_filter = None
            acl_summary = None
            normalized_ts = version_pin.query_ts
            active_rev_set = set(version_pin.active_revision_ids)
            allowed_rev_set = set(version_pin.allowed_revision_ids)
            lineage_digest = version_pin.lineage_digest
            acl_digest = version_pin.acl_digest
        else:
            rev_filter = self.revision_service.resolve_active_at(query_ts)
            active_rev_set = set(rev_filter.active_revision_ids)

            acl_summary = self.acl_service.authorize_candidates(
                auditor_id=auditor_id,
                engagement_id=engagement_id,
                query_ts=query_ts,
                candidates=list(unique_candidates.values()),
            )
            allowed_rev_set = set(acl_summary.allowed_revision_ids)
            normalized_ts = acl_summary.query_ts
            lineage_digest = rev_filter.lineage_digest
            acl_digest = acl_summary.acl_digest

        denied_rev_ids = tuple(
            sorted(rid for rid in unique_candidates if rid not in allowed_rev_set)
        )
        pruned_rev_ids = tuple(
            sorted(rid for rid in unique_candidates if rid not in active_rev_set)
        )

        cache_key = compute_stable_digest(
            {
                "query_text": query_text.strip(),
                "auditor_id": auditor_id,
                "engagement_id": engagement_id,
                "query_ts": normalized_ts,
                "acl_digest": acl_digest,
                "lineage_digest": lineage_digest,
                "config_digest": self.config_digest(),
                "lex_scale": lexical_scale_multiplier,
                "sem_scale": semantic_scale_multiplier,
            }
        )

        if not bypass_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return RetrievalResponse(
                    query_text=cached.query_text,
                    auditor_id=cached.auditor_id,
                    engagement_id=cached.engagement_id,
                    query_ts=cached.query_ts,
                    cache_key=cached.cache_key,
                    cache_hit=True,
                    acl_digest=cached.acl_digest,
                    lineage_digest=cached.lineage_digest,
                    eligible_chunk_count=cached.eligible_chunk_count,
                    blocked_unauthorized_count=cached.blocked_unauthorized_count,
                    pruned_inactive_revision_count=cached.pruned_inactive_revision_count,
                    blocked_revision_ids=cached.blocked_revision_ids,
                    pruned_revision_ids=cached.pruned_revision_ids,
                    hits=cached.hits,
                )

        # Pre-filter strictly BEFORE scoring so unauthorized/superseded texts never influence IDF or ranks
        eligible_chunks = [
            chunk
            for chunk in indexed_chunks
            if chunk.revision_id in active_rev_set and chunk.revision_id in allowed_rev_set
        ]

        query_tokens = self.indexer_service.tokenize_query(query_text)
        query_terms = [tok.canonical for tok in query_tokens]

        lex_scores = compute_bm25_scores(
            query_terms,
            eligible_chunks,
            k1=self.config.bm25_k1,
            b=self.config.bm25_b,
            scale_multiplier=lexical_scale_multiplier,
        )
        sem_scores = compute_semantic_scores(
            query_terms,
            eligible_chunks,
            dim=self.config.embedding_dim,
            scale_multiplier=semantic_scale_multiplier,
        )
        fused_hits: list[RetrievalHit] = fuse_rrf_with_ips(
            eligible_chunks,
            lex_scores,
            sem_scores,
            self.config,
        )

        response = RetrievalResponse(
            query_text=query_text,
            auditor_id=auditor_id,
            engagement_id=engagement_id,
            query_ts=normalized_ts,
            cache_key=cache_key,
            cache_hit=False,
            acl_digest=acl_digest,
            lineage_digest=lineage_digest,
            eligible_chunk_count=len(eligible_chunks),
            blocked_unauthorized_count=len(denied_rev_ids),
            pruned_inactive_revision_count=len(pruned_rev_ids),
            blocked_revision_ids=denied_rev_ids,
            pruned_revision_ids=pruned_rev_ids,
            hits=tuple(fused_hits),
        )
        if not bypass_cache:
            self._cache.put(cache_key, response)
        return response
