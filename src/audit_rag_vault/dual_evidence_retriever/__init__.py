"""Pre-filtered dual-channel BM25 + semantic vector RRF retriever with IPS debiasing and cache invalidation."""

from .contracts import (
    ChannelScoreDetail,
    RetrievalConfig,
    RetrievalHit,
    RetrievalResponse,
)
from .service import DualEvidenceRetrieverService

__all__ = [
    "ChannelScoreDetail",
    "DualEvidenceRetrieverService",
    "RetrievalConfig",
    "RetrievalHit",
    "RetrievalResponse",
]
