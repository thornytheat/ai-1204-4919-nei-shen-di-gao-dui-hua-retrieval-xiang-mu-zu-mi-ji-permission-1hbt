"""Data contracts for workpaper chunk indexing and verbatim character offset tracking."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class ChunkingConfig:
    """Parameters controlling sentence-aware workpaper chunking and offset alignment."""

    max_chars: int = 260
    overlap_chars: int = 40
    min_chunk_chars: int = 24
    preserve_subject_codes: bool = True

    def validate(self) -> None:
        if self.max_chars < 32:
            raise ValueError("max_chars must be >= 32")
        if self.overlap_chars < 0 or self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")
        if self.min_chunk_chars < 1:
            raise ValueError("min_chunk_chars must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class WorkpaperSourceDoc:
    """Raw workpaper revision text awaiting character-offset indexing."""

    revision_id: str
    workpaper_id: str
    engagement_id: str
    title: str
    clearance_level: str
    content: str
    historical_exposure_rank: int = 1

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class OffsetToken:
    """Single normalized token pinned to its exact half-open [char_start, char_end) raw slice."""

    canonical: str
    raw_surface: str
    token_kind: str
    char_start: int
    char_end: int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class IndexedChunk:
    """Chunk of a workpaper revision carrying exact raw offsets, tokens, and extracted audit codes."""

    chunk_id: str
    revision_id: str
    workpaper_id: str
    engagement_id: str
    title: str
    clearance_level: str
    char_start: int
    char_end: int
    raw_text: str
    normalized_text: str
    tokens: tuple[OffsetToken, ...]
    subject_codes: tuple[str, ...]
    monetary_spans: tuple[OffsetToken, ...]
    historical_exposure_rank: int = 1

    def canonical_terms(self) -> list[str]:
        return [tok.canonical for tok in self.tokens]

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
            "normalized_text": self.normalized_text,
            "tokens": [tok.to_dict() for tok in self.tokens],
            "subject_codes": list(self.subject_codes),
            "monetary_spans": [tok.to_dict() for tok in self.monetary_spans],
            "historical_exposure_rank": self.historical_exposure_rank,
        }


@dataclasses.dataclass(frozen=True)
class SpanVerificationResult:
    """Result of verifying whether a [char_start, char_end) slice matches raw source verbatim."""

    valid: bool
    extracted_raw: str
    expected_excerpt: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
