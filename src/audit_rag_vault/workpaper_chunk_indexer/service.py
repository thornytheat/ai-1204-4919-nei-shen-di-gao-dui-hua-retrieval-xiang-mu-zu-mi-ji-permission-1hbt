"""Public service facade for indexing internal audit workpapers with exact character offsets."""

from __future__ import annotations

from typing import Sequence

from .contracts import (
    ChunkingConfig,
    IndexedChunk,
    OffsetToken,
    SpanVerificationResult,
    WorkpaperSourceDoc,
)
from .span_segmenter import (
    build_nfkc_alignment,
    extract_unique_codes,
    map_normalized_span_to_raw,
    split_raw_into_chunk_bounds,
    tokenize_with_offsets,
)


class WorkpaperChunkIndexerService:
    """Indexes raw workpaper revisions into verifiable character-offset chunks and tokens."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()
        self.config.validate()

    def index_workpaper(self, doc: WorkpaperSourceDoc) -> list[IndexedChunk]:
        """Chunk a single workpaper revision while preserving exact raw [start, end) offsets."""
        bounds = split_raw_into_chunk_bounds(doc.content, self.config)
        chunks: list[IndexedChunk] = []
        for idx, (char_start, char_end) in enumerate(bounds):
            slice_raw = doc.content[char_start:char_end]
            norm_text, _ = build_nfkc_alignment(slice_raw)
            tokens = tokenize_with_offsets(slice_raw, base_offset=char_start)
            subject_codes = extract_unique_codes(tokens)
            monetary_spans = tuple(tok for tok in tokens if tok.token_kind == "MONETARY")
            chunk_id = f"{doc.revision_id}#C{idx:02d}"
            chunks.append(
                IndexedChunk(
                    chunk_id=chunk_id,
                    revision_id=doc.revision_id,
                    workpaper_id=doc.workpaper_id,
                    engagement_id=doc.engagement_id,
                    title=doc.title,
                    clearance_level=doc.clearance_level,
                    char_start=char_start,
                    char_end=char_end,
                    raw_text=slice_raw,
                    normalized_text=norm_text,
                    tokens=tuple(tokens),
                    subject_codes=subject_codes,
                    monetary_spans=monetary_spans,
                    historical_exposure_rank=doc.historical_exposure_rank,
                )
            )
        return chunks

    def index_batch(self, docs: Sequence[WorkpaperSourceDoc]) -> list[IndexedChunk]:
        """Index multiple workpaper revisions in deterministic order."""
        indexed: list[IndexedChunk] = []
        for doc in docs:
            indexed.extend(self.index_workpaper(doc))
        return indexed

    def locate_normalized_substring(self, raw_text: str, needle: str) -> tuple[int, int] | None:
        """Locate a normalized query substring inside raw_text and return its exact raw [start, end)."""
        norm_raw, span_map = build_nfkc_alignment(raw_text)
        norm_needle, _ = build_nfkc_alignment(needle)
        if not norm_needle:
            return None
        pos = norm_raw.lower().find(norm_needle.lower())
        if pos == -1:
            return None
        return map_normalized_span_to_raw(raw_text, span_map, pos, pos + len(norm_needle))

    def verify_raw_span(
        self,
        raw_text: str,
        char_start: int,
        char_end: int,
        expected_excerpt: str,
    ) -> SpanVerificationResult:
        """Confirm that raw_text[char_start:char_end] equals expected_excerpt verbatim."""
        if char_start < 0 or char_end > len(raw_text) or char_end <= char_start:
            return SpanVerificationResult(
                valid=False,
                extracted_raw="",
                expected_excerpt=expected_excerpt,
                reason="SPAN_OUT_OF_BOUNDS",
            )
        extracted = raw_text[char_start:char_end]
        if extracted == expected_excerpt:
            return SpanVerificationResult(
                valid=True,
                extracted_raw=extracted,
                expected_excerpt=expected_excerpt,
                reason="EXACT_MATCH",
            )
        return SpanVerificationResult(
            valid=False,
            extracted_raw=extracted,
            expected_excerpt=expected_excerpt,
            reason="VERBATIM_MISMATCH",
        )

    def tokenize_query(self, query_text: str) -> list[OffsetToken]:
        """Tokenize an incoming auditor query using the identical canonicalization rules."""
        return tokenize_with_offsets(query_text, base_offset=0)
