"""Workpaper chunk indexing with exact raw character-level [start, end) offset alignment."""

from .contracts import (
    ChunkingConfig,
    IndexedChunk,
    OffsetToken,
    SpanVerificationResult,
    WorkpaperSourceDoc,
)
from .service import WorkpaperChunkIndexerService

__all__ = [
    "ChunkingConfig",
    "IndexedChunk",
    "OffsetToken",
    "SpanVerificationResult",
    "WorkpaperChunkIndexerService",
    "WorkpaperSourceDoc",
]
