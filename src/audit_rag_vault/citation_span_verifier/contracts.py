"""Data contracts for sentence-level citation verification, calibration, and abstention verdicts."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class VerificationConfig:
    """Thresholds for temperature-calibrated grounding probability and OOD rejection."""

    default_temperature: float = 1.85
    min_grounded_prob: float = 0.52
    ood_energy_threshold: float = -0.38
    min_token_overlap: float = 0.22
    strict_numeric_match: bool = True

    def validate(self) -> None:
        if self.default_temperature <= 0.0:
            raise ValueError("default_temperature must be > 0")
        if not (0.0 < self.min_grounded_prob < 1.0):
            raise ValueError("min_grounded_prob must be in (0, 1)")
        if not (0.0 <= self.min_token_overlap <= 1.0):
            raise ValueError("min_token_overlap must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CalibrationMetrics:
    """Comparison of uncalibrated vs temperature-scaled Expected Calibration Error (ECE)."""

    temperature: float
    raw_ece: float
    calibrated_ece: float
    raw_nll: float
    calibrated_nll: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 6),
            "raw_ece": round(self.raw_ece, 6),
            "calibrated_ece": round(self.calibrated_ece, 6),
            "raw_nll": round(self.raw_nll, 6),
            "calibrated_nll": round(self.calibrated_nll, 6),
            "sample_count": self.sample_count,
        }


@dataclasses.dataclass(frozen=True)
class CitationSpan:
    """Verified character-level reference [char_start, char_end) pinned to an active workpaper revision."""

    revision_id: str
    workpaper_id: str
    chunk_id: str
    char_start: int
    char_end: int
    quoted_raw: str
    verbatim_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class SentenceVerification:
    """Verification verdict for a single output sentence and its supporting citations."""

    sentence_index: int
    sentence_text: str
    grounded: bool
    raw_logit: float
    calibrated_prob: float
    token_overlap: float
    numeric_consistent: bool
    reason_code: str
    citations: tuple[CitationSpan, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence_index": self.sentence_index,
            "sentence_text": self.sentence_text,
            "grounded": self.grounded,
            "raw_logit": round(self.raw_logit, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "token_overlap": round(self.token_overlap, 6),
            "numeric_consistent": self.numeric_consistent,
            "reason_code": self.reason_code,
            "citations": [c.to_dict() for c in self.citations],
        }


@dataclasses.dataclass(frozen=True)
class VerificationReport:
    """Final sentence-by-sentence verification report with explicit abstention decision."""

    abstained: bool
    abstention_code: str | None
    abstention_message: str | None
    temperature: float
    ood_energy: float
    overall_calibrated_prob: float
    sentences: tuple[SentenceVerification, ...]
    cited_revision_ids: tuple[str, ...]
    unauthorized_citation_attempts: int
    inactive_citation_attempts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "abstained": self.abstained,
            "abstention_code": self.abstention_code,
            "abstention_message": self.abstention_message,
            "temperature": round(self.temperature, 6),
            "ood_energy": round(self.ood_energy, 6),
            "overall_calibrated_prob": round(self.overall_calibrated_prob, 6),
            "sentences": [s.to_dict() for s in self.sentences],
            "cited_revision_ids": list(self.cited_revision_ids),
            "unauthorized_citation_attempts": self.unauthorized_citation_attempts,
            "inactive_citation_attempts": self.inactive_citation_attempts,
        }
