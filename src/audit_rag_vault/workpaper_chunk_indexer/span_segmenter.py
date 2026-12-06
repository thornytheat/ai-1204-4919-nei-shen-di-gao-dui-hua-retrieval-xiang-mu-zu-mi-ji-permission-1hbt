"""Exact raw character-level [start, end) offset alignment and mixed CJK/financial tokenization."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from .contracts import ChunkingConfig, OffsetToken

_SUBJECT_CODE_RE = re.compile(r"(?<![#\w.-])\d{4}\.\d{2}(?:[-/][A-Za-z0-9]{2,8})?\b")
_CURRENCY_PREFIX = r"(?:￥|¥|＄|\$|€|£|RMB|USD|EUR|HKD)"
_NUM_CHARS = r"[0-9０-９](?:[0-9０-９,，.．]*[0-9０-９])?"
_MONETARY_RE = re.compile(
    rf"(?:{_CURRENCY_PREFIX}\s*{_NUM_CHARS})|(?:{_NUM_CHARS}\s*(?:%|％|万元|元|美元|欧元))"
)
_VOUCHER_RE = re.compile(r"#[A-Za-z]{1,6}-\d{2,8}\b")
_SENTENCE_BREAKS = set("。！？；!?;。\n")


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF


def _is_combining(ch: str) -> bool:
    return unicodedata.combining(ch) != 0


def _canonicalize_surface(surface: str) -> str:
    """Normalize fullwidth numerals/symbols and combining accents into stable lookup form."""
    nfkc = unicodedata.normalize("NFKC", surface)
    decomposed = unicodedata.normalize("NFD", nfkc)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    compact = stripped.replace(",", "").replace(" ", "").lower()
    return compact


def build_nfkc_alignment(raw_text: str) -> tuple[str, list[tuple[int, int]]]:
    """Build NFKC normalized text alongside exact per-character raw [start, end) intervals.

    Every character in the returned normalized string maps back to the half-open slice
    [raw_start, raw_end) in raw_text that produced it, preserving exact indices across
    combining marks (e.g., e + U+0301), ligatures, fullwidth numerals, and emoji.
    """
    norm_chars: list[str] = []
    span_map: list[tuple[int, int]] = []
    n = len(raw_text)
    idx = 0
    while idx < n:
        cluster_start = idx
        idx += 1
        while idx < n and _is_combining(raw_text[idx]):
            idx += 1
        cluster = raw_text[cluster_start:idx]
        normalized = unicodedata.normalize("NFKC", cluster)
        if not normalized:
            continue
        for ch in normalized:
            norm_chars.append(ch)
            span_map.append((cluster_start, idx))
    return "".join(norm_chars), span_map


def map_normalized_span_to_raw(
    raw_text: str,
    span_map: list[tuple[int, int]],
    norm_start: int,
    norm_end: int,
) -> tuple[int, int]:
    """Translate a half-open [norm_start, norm_end) range on NFKC text back to raw [start, end)."""
    if norm_start < 0 or norm_end <= norm_start or norm_end > len(span_map):
        return (0, 0)
    raw_start = span_map[norm_start][0]
    raw_end = span_map[norm_end - 1][1]
    raw_start = max(0, min(raw_start, len(raw_text)))
    raw_end = max(raw_start, min(raw_end, len(raw_text)))
    return (raw_start, raw_end)


def tokenize_with_offsets(raw_text: str, base_offset: int = 0) -> list[OffsetToken]:
    """Extract domain-aware tokens with exact raw [char_start, char_end) offsets."""
    tokens: list[OffsetToken] = []
    occupied_spans: list[tuple[int, int]] = []

    def add_token(canonical: str, start: int, end: int, kind: str) -> None:
        if end <= start or not canonical:
            return
        tokens.append(
            OffsetToken(
                canonical=canonical,
                raw_surface=raw_text[start:end],
                token_kind=kind,
                char_start=base_offset + start,
                char_end=base_offset + end,
            )
        )

    for match in _VOUCHER_RE.finditer(raw_text):
        start, end = match.span()
        add_token(_canonicalize_surface(match.group(0)), start, end, "VOUCHER_CODE")
        occupied_spans.append((start, end))

    for match in _SUBJECT_CODE_RE.finditer(raw_text):
        start, end = match.span()
        if any(s <= start and end <= e for s, e in occupied_spans):
            continue
        canon = _canonicalize_surface(match.group(0))
        add_token(canon, start, end, "SUBJECT_CODE")
        occupied_spans.append((start, end))

    for match in _MONETARY_RE.finditer(raw_text):
        start, end = match.span()
        if any(s <= start and end <= e for s, e in occupied_spans):
            continue
        raw_val = match.group(0)
        canon = _canonicalize_surface(raw_val)
        add_token(canon, start, end, "MONETARY")
        digits_only = re.sub(r"[^0-9.]", "", canon)
        if digits_only and digits_only != canon:
            add_token(digits_only, start, end, "NUMERIC_VALUE")
        occupied_spans.append((start, end))

    n = len(raw_text)
    i = 0
    while i < n:
        ch = raw_text[i]
        if _is_cjk_char(ch):
            run_start = i
            while i < n and _is_cjk_char(raw_text[i]):
                i += 1
            run_end = i
            for pos in range(run_start, run_end):
                add_token(raw_text[pos], pos, pos + 1, "CJK_CHAR")
                if pos + 2 <= run_end:
                    add_token(raw_text[pos : pos + 2], pos, pos + 2, "CJK_BIGRAM")
            continue

        if ch.isalpha() or ch.isdigit():
            word_start = i
            i += 1
            while i < n and (
                raw_text[i].isalnum()
                or _is_combining(raw_text[i])
                or raw_text[i] in {"_", "-", "."}
            ):
                if raw_text[i] in {"-", "."} and (i + 1 >= n or not raw_text[i + 1].isalnum()):
                    break
                i += 1
            word_end = i
            if not any(s <= word_start and word_end <= e for s, e in occupied_spans):
                canon = _canonicalize_surface(raw_text[word_start:word_end])
                if canon:
                    add_token(canon, word_start, word_end, "ALNUM")
            continue
        i += 1

    tokens.sort(key=lambda t: (t.char_start, t.char_end, t.token_kind))
    return tokens


def _protected_ranges(raw_text: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for regex in (_SUBJECT_CODE_RE, _MONETARY_RE, _VOUCHER_RE):
        for match in regex.finditer(raw_text):
            ranges.append(match.span())
    ranges.sort()
    return ranges


def _adjust_boundary(raw_text: str, pos: int, protected: list[tuple[int, int]], forward: bool) -> int:
    """Keep chunk boundaries outside combining sequences and atomic subject/currency tokens."""
    n = len(raw_text)
    pos = max(0, min(pos, n))
    for start, end in protected:
        if start < pos < end:
            pos = end if forward else start
    while 0 < pos < n and _is_combining(raw_text[pos]):
        pos = pos + 1 if forward else pos - 1
    return max(0, min(pos, n))


def split_raw_into_chunk_bounds(raw_text: str, config: ChunkingConfig) -> list[tuple[int, int]]:
    """Split raw_text into half-open [start, end) chunk intervals without shifting raw offsets."""
    config.validate()
    n = len(raw_text)
    if n == 0:
        return []
    if n <= config.max_chars:
        return [(0, n)]

    protected = _protected_ranges(raw_text) if config.preserve_subject_codes else []
    bounds: list[tuple[int, int]] = []
    cursor = 0
    while cursor < n:
        hard_end = min(cursor + config.max_chars, n)
        if hard_end < n:
            best_break = -1
            search_floor = cursor + max(config.min_chunk_chars, config.max_chars // 2)
            for idx in range(hard_end, search_floor, -1):
                if raw_text[idx - 1] in _SENTENCE_BREAKS:
                    best_break = idx
                    break
            end = best_break if best_break != -1 else hard_end
            end = _adjust_boundary(raw_text, end, protected, forward=True)
            if end <= cursor:
                end = min(n, cursor + config.max_chars)
        else:
            end = n

        bounds.append((cursor, end))
        if end >= n:
            break
        next_cursor = max(cursor + 1, end - config.overlap_chars)
        next_cursor = _adjust_boundary(raw_text, next_cursor, protected, forward=False)
        if next_cursor <= cursor:
            next_cursor = end
        cursor = next_cursor
    return bounds


def extract_unique_codes(tokens: Iterable[OffsetToken]) -> tuple[str, ...]:
    seen: list[str] = []
    for tok in tokens:
        if tok.token_kind == "SUBJECT_CODE" and tok.canonical not in seen:
            seen.append(tok.canonical)
    return tuple(seen)
