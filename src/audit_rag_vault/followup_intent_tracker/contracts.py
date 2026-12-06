"""Data contracts for multi-turn auditor follow-up state tracking and beam query rewriting."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class BeamRewriteConfig:
    """Hyperparameters governing length-normalized beam search and repeat blocking."""

    beam_width: int = 4
    max_terms: int = 10
    length_penalty_alpha: float = 0.7
    no_repeat_ngram_size: int = 2
    min_rewrite_terms: int = 3

    def validate(self) -> None:
        if self.beam_width < 1:
            raise ValueError("beam_width must be >= 1")
        if self.max_terms < self.min_rewrite_terms:
            raise ValueError("max_terms must be >= min_rewrite_terms")
        if self.no_repeat_ngram_size < 1:
            raise ValueError("no_repeat_ngram_size must be >= 1")
        if self.length_penalty_alpha < 0.0:
            raise ValueError("length_penalty_alpha must be >= 0.0")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class DialogueTurn:
    """Single auditor turn within an interactive workpaper inspection session."""

    turn_index: int
    utterance: str
    engagement_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class IntentSlotSpan:
    """Tagged slot extracted via constrained Viterbi BIO sequence decoding."""

    slot_type: str
    value: str
    bio_tags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_type": self.slot_type,
            "value": self.value,
            "bio_tags": list(self.bio_tags),
        }


@dataclasses.dataclass(frozen=True)
class TrackerState:
    """Carried dialogue focus across multi-turn internal audit follow-ups."""

    session_id: str
    active_subject_codes: tuple[str, ...] = ()
    active_topics: tuple[str, ...] = ()
    active_entities: tuple[str, ...] = ()
    active_periods: tuple[str, ...] = ()
    turn_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "active_subject_codes": list(self.active_subject_codes),
            "active_topics": list(self.active_topics),
            "active_entities": list(self.active_entities),
            "active_periods": list(self.active_periods),
            "turn_count": self.turn_count,
        }


@dataclasses.dataclass(frozen=True)
class BeamCandidate:
    """One ranked hypothesis produced by length-normalized, repeat-blocked beam search."""

    terms: tuple[str, ...]
    raw_log_prob: float
    normalized_score: float
    blocked_repeats: int

    @property
    def query_text(self) -> str:
        return " ".join(self.terms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_text": self.query_text,
            "terms": list(self.terms),
            "raw_log_prob": round(self.raw_log_prob, 6),
            "normalized_score": round(self.normalized_score, 6),
            "blocked_repeats": self.blocked_repeats,
        }


@dataclasses.dataclass(frozen=True)
class RewriteResult:
    """Resolved standalone retrieval query, BIO slot tags, and updated tracker state."""

    original_utterance: str
    rewritten_query: str
    coreference_resolved: bool
    bio_tag_sequence: tuple[str, ...]
    slots: tuple[IntentSlotSpan, ...]
    candidates: tuple[BeamCandidate, ...]
    updated_state: TrackerState

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_utterance": self.original_utterance,
            "rewritten_query": self.rewritten_query,
            "coreference_resolved": self.coreference_resolved,
            "bio_tag_sequence": list(self.bio_tag_sequence),
            "slots": [slot.to_dict() for slot in self.slots],
            "candidates": [cand.to_dict() for cand in self.candidates],
            "updated_state": self.updated_state.to_dict(),
        }
