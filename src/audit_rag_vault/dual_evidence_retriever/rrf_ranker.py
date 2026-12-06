"""BM25 lexical scorer, deterministic dense semantic projection, scale-invariant RRF+IPS fusion, and digest cache."""

from __future__ import annotations

import collections
import hashlib
import math
from typing import Sequence

from audit_rag_vault.workpaper_chunk_indexer.contracts import IndexedChunk

from .contracts import ChannelScoreDetail, RetrievalConfig, RetrievalHit, RetrievalResponse

_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("应收账款", "坏账", "账龄", "函证", "1122", "退货", "补提"),
    ("应付账款", "暂估", "跨期", "负债", "供应商", "2202", "入库单"),
    ("银行存款", "资金池", "票据", "贴现", "关联方", "舞弊", "1002"),
    ("存货", "跌价", "库龄", "呆滞料", "盘点", "1405"),
    ("采购", "招标", "围标", "投标", "外包", "5301"),
    ("主营业务收入", "截止", "发货单", "提前确认", "6001"),
)


def _term_frequencies(terms: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in terms:
        counts[t] = counts.get(t, 0) + 1
    return counts


def compute_bm25_scores(
    query_terms: Sequence[str],
    chunks: Sequence[IndexedChunk],
    k1: float = 1.5,
    b: float = 0.75,
    scale_multiplier: float = 1.0,
) -> dict[str, float]:
    """Compute Okapi BM25 lexical relevance strictly over the pre-filtered authorized chunk pool."""
    if not chunks or not query_terms:
        return {c.chunk_id: 0.0 for c in chunks}

    n_docs = len(chunks)
    doc_tfs: list[tuple[IndexedChunk, dict[str, int], int]] = []
    df: dict[str, int] = {}
    total_len = 0

    for chunk in chunks:
        terms = chunk.canonical_terms()
        tf = _term_frequencies(terms)
        doc_len = max(1, len(terms))
        total_len += doc_len
        doc_tfs.append((chunk, tf, doc_len))
        for term in tf:
            df[term] = df.get(term, 0) + 1

    avgdl = max(1.0, total_len / n_docs)
    unique_query = list(dict.fromkeys(query_terms))
    scores: dict[str, float] = {}

    for chunk, tf, doc_len in doc_tfs:
        total = 0.0
        for qterm in unique_query:
            freq = tf.get(qterm, 0)
            if freq <= 0:
                continue
            doc_freq = df.get(qterm, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
            term_boost = 2.4 if qterm in chunk.subject_codes else 1.0
            total += idf * ((freq * (k1 + 1.0)) / denom) * term_boost
        scores[chunk.chunk_id] = total * scale_multiplier
    return scores


def _hash_feature_to_dim(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw_int = int.from_bytes(digest, "big")
    bucket = raw_int % dim
    sign = 1.0 if ((raw_int >> 16) & 1) == 0 else -1.0
    return bucket, sign


def build_dense_embedding(terms: Sequence[str], dim: int = 64) -> list[float]:
    """Build deterministic L2-normalized dense semantic vector with audit concept axes."""
    vec = [0.0] * dim
    if not terms:
        return vec

    joined = " ".join(terms)
    for term in terms:
        weight = 1.8 if len(term) >= 4 else (1.2 if len(term) >= 2 else 0.45)
        bucket, sign = _hash_feature_to_dim(f"tok:{term}", dim)
        vec[bucket] += sign * weight
        if len(term) >= 3:
            for i in range(len(term) - 2):
                tri = term[i : i + 3]
                b2, s2 = _hash_feature_to_dim(f"tri:{tri}", dim)
                vec[b2] += s2 * 0.35

    for g_idx, group in enumerate(_CONCEPT_GROUPS):
        hits = sum(1 for kw in group if kw in joined)
        if hits > 0:
            axis = g_idx % dim
            vec[axis] += 1.75 * math.log1p(hits)

    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    return max(-1.0, min(1.0, dot))


def compute_semantic_scores(
    query_terms: Sequence[str],
    chunks: Sequence[IndexedChunk],
    dim: int = 64,
    scale_multiplier: float = 1.0,
) -> dict[str, float]:
    """Compute dense cosine similarity scores for pre-filtered authorized chunks."""
    if not chunks or not query_terms:
        return {c.chunk_id: 0.0 for c in chunks}
    q_vec = build_dense_embedding(query_terms, dim=dim)
    scores: dict[str, float] = {}
    for chunk in chunks:
        d_vec = build_dense_embedding(chunk.canonical_terms(), dim=dim)
        scores[chunk.chunk_id] = cosine_similarity(q_vec, d_vec) * scale_multiplier
    return scores


def _rank_descending(score_map: dict[str, float]) -> dict[str, int]:
    """Assign 1-based ordinal ranks strictly by descending score (tie-broken by chunk_id)."""
    ordered = sorted(score_map.items(), key=lambda item: (-item[1], item[0]))
    return {chunk_id: rank for rank, (chunk_id, _) in enumerate(ordered, start=1)}


def fuse_rrf_with_ips(
    chunks: Sequence[IndexedChunk],
    lexical_scores: dict[str, float],
    semantic_scores: dict[str, float],
    config: RetrievalConfig,
) -> list[RetrievalHit]:
    """Scale-invariant Reciprocal Rank Fusion with IPS exposure-bias correction.

    Because RRF depends solely on per-channel ordinal ranks (rank_lex, rank_sem), multiplying
    either lexical_scores or semantic_scores by any positive constant (e.g. 250x) leaves
    both ranks and fused ordering strictly invariant. IPS debiasing uplifts under-exposed
    tail evidence with positive relevance without depending on raw channel score magnitude.
    """
    if not chunks:
        return []
    lex_ranks = _rank_descending(lexical_scores)
    sem_ranks = _rank_descending(semantic_scores)

    hits: list[RetrievalHit] = []
    for chunk in chunks:
        cid = chunk.chunk_id
        lex_raw = lexical_scores.get(cid, 0.0)
        sem_raw = semantic_scores.get(cid, 0.0)
        r_lex = lex_ranks[cid]
        r_sem = sem_ranks[cid]

        rrf_base = (config.lexical_weight / (config.rrf_k + r_lex)) + (
            config.semantic_weight / (config.rrf_k + r_sem)
        )
        exposure_rank = max(1, int(chunk.historical_exposure_rank))
        propensity = 1.0 / (exposure_rank ** config.ips_gamma)
        # Sign-only gate preserves strict invariance under any positive channel scale c > 0
        has_positive_signal = lex_raw > 0.0 and sem_raw > 0.0
        if config.enable_ips_debias and has_positive_signal:
            inv_prop = min(3.0, 1.0 / max(propensity, 1e-6))
            ips_multiplier = 1.0 + config.ips_boost_strength * math.log1p(inv_prop - 1.0)
        else:
            ips_multiplier = 1.0
        fused = rrf_base * ips_multiplier

        hits.append(
            RetrievalHit(
                chunk_id=chunk.chunk_id,
                revision_id=chunk.revision_id,
                workpaper_id=chunk.workpaper_id,
                engagement_id=chunk.engagement_id,
                title=chunk.title,
                clearance_level=chunk.clearance_level,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                raw_text=chunk.raw_text,
                subject_codes=chunk.subject_codes,
                scores=ChannelScoreDetail(
                    lexical_bm25_raw=lex_raw,
                    lexical_rank=r_lex,
                    semantic_cosine_raw=sem_raw,
                    semantic_rank=r_sem,
                    rrf_base_score=rrf_base,
                    ips_propensity=propensity,
                    fused_score=fused,
                ),
            )
        )

    hits.sort(
        key=lambda h: (
            -h.scores.fused_score,
            h.scores.lexical_rank + h.scores.semantic_rank,
            h.chunk_id,
        )
    )
    return hits[: config.top_k]


class DigestInvalidatedLruCache:
    """LRU retrieval cache keyed by query + ACL digest + revision lineage + config hash."""

    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries = max(1, max_entries)
        self._store: collections.OrderedDict[str, RetrievalResponse] = collections.OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> RetrievalResponse | None:
        if key not in self._store:
            self.misses += 1
            return None
        self.hits += 1
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: str, value: RetrievalResponse) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def size(self) -> int:
        return len(self._store)
