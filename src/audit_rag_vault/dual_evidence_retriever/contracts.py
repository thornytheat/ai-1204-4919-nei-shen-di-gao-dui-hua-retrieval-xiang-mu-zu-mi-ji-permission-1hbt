"""Data contracts for pre-filtered BM25 + dense vector RRF retrieval and cache telemetry."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class RetrievalConfig:
    """Hyperparameters for BM25, hashed semantic projection, RRF fusion, and IPS debiasing."""

    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    lexical_weight: float = 0.55
    semantic_weight: float = 0.45
    embedding_dim: int = 64
    ips_gamma: float = 0.65
    ips_boost_strength: float = 0.008
    top_k: int = 5
    cache_max_entries: int = 256
    enable_ips_debias: bool = True

    def validate(self) -> None:
        if self.bm25_k1 <= 0.0:
            raise ValueError("bm25_k1 must be > 0")
        if not (0.0 <= self.bm25_b <= 1.0):
            raise ValueError("bm25_b must be in [0, 1]")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if self.embedding_dim < 8:
            raise ValueError("embedding_dim must be >= 8")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ChannelScoreDetail:
    """Raw scores, per-channel ranks, and IPS exposure weight for one retrieved chunk."""

    lexical_bm25_raw: float
    lexical_rank: int
    semantic_cosine_raw: float
    semantic_rank: int
    rrf_base_score: float
    ips_propensity: float
    fused_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "lexical_bm25_raw": round(self.lexical_bm25_raw, 6),
            "lexical_rank": self.lexical_rank,
            "semantic_cosine_raw": round(self.semantic_cosine_raw, 6),
            "semantic_rank": self.semantic_rank,
            "rrf_base_score": round(self.rrf_base_score, 6),
            "ips_propensity": round(self.ips_propensity, 6),
            "fused_score": round(self.fused_score, 6),
        }


@dataclasses.dataclass(frozen=True)
class RetrievalHit:
    """Single authorized, active workpaper chunk returned by dual-channel RRF retrieval."""

    chunk_id: str
    revision_id: str
    workpaper_id: str
    engagement_id: str
    title: str
    clearance_level: str
    char_start: int
    char_end: int
    raw_text: str
    subject_codes: tuple[str, ...]
    scores: ChannelScoreDetail

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "revision_id": self.revision_id,
            "workpaper_id": self.workpaper_id,
            "engagement_id": self.engagement_id,
            "title": self.title,
            "clearance_level": self.clearance_level,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "raw_text": self.raw_text,
            "subject_codes": list(self.subject_codes),
            "scores": self.scores.to_dict(),
        }


@dataclasses.dataclass(frozen=True)
class RetrievalResponse:
    """Complete pre-filtered retrieval response including cache hit status and pruning counters."""

    query_text: str
    auditor_id: str
    engagement_id: str
    query_ts: str
    cache_key: str
    cache_hit: bool
    acl_digest: str
    lineage_digest: str
    eligible_chunk_count: int
    blocked_unauthorized_count: int
    pruned_inactive_revision_count: int
    blocked_revision_ids: tuple[str, ...]
    pruned_revision_ids: tuple[str, ...]
    hits: tuple[RetrievalHit, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_text": self.query_text,
            "auditor_id": self.auditor_id,
            "engagement_id": self.engagement_id,
            "query_ts": self.query_ts,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "acl_digest": self.acl_digest,
            "lineage_digest": self.lineage_digest,
            "eligible_chunk_count": self.eligible_chunk_count,
            "blocked_unauthorized_count": self.blocked_unauthorized_count,
            "pruned_inactive_revision_count": self.pruned_inactive_revision_count,
            "blocked_revision_ids": list(self.blocked_revision_ids),
            "pruned_revision_ids": list(self.pruned_revision_ids),
            "hits": [h.to_dict() for h in self.hits],
        }
