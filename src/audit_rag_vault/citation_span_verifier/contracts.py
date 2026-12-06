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
    # Multi-segment conflict adjudication caliber:
    # auto   -> fan out across all authorized active hits sharing a queried subject code only
    #           when >=2 distinct revisions cover that subject (fast single-segment path otherwise)
    # always -> always run the bounded parallel multi-segment scan
    # never  -> legacy highest-score single-segment entry only (conflicts are NOT cross-checked)
    multi_segment_review: str = "auto"
    max_parallel_revisions: int = 4
    max_sentences_per_revision: int = 3
    # escalate  -> conflicting same-caliber amounts force an explicit ABSTAIN_* conflict verdict
    #              with every side cited (default; conflicts are never silently dropped)
    # flag_all  -> keep the grounded answer but attach a conflict flag for manual review
    on_amount_conflict: str = "escalate"
    amount_conflict_relative_tolerance: float = 0.0

    def validate(self) -> None:
        if self.default_temperature <= 0.0:
            raise ValueError("default_temperature must be > 0")
        if not (0.0 < self.min_grounded_prob < 1.0):
            raise ValueError("min_grounded_prob must be in (0, 1)")
        if not (0.0 <= self.min_token_overlap <= 1.0):
            raise ValueError("min_token_overlap must be in [0, 1]")
        if self.multi_segment_review not in {"auto", "always", "never"}:
            raise ValueError("multi_segment_review must be 'auto', 'always', or 'never'")
        if self.max_parallel_revisions < 1:
            raise ValueError("max_parallel_revisions must be >= 1")
        if self.max_sentences_per_revision < 1:
            raise ValueError("max_sentences_per_revision must be >= 1")
        if self.on_amount_conflict not in {"escalate", "flag_all"}:
            raise ValueError("on_amount_conflict must be 'escalate' or 'flag_all'")
        if self.amount_conflict_relative_tolerance < 0.0:
            raise ValueError("amount_conflict_relative_tolerance must be >= 0")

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
class AmountClaim:
    """One normalized quantitative assertion (money or percentage) pinned to a raw revision span."""

    subject_code: str
    metric: str
    metric_label: str
    unit: str
    currency: str | None
    amount_raw: str
    amount_value: float
    amount_normalized: str
    is_percent: bool
    revision_id: str
    workpaper_id: str
    chunk_id: str
    char_start: int
    char_end: int
    context: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class AmountConflictSide:
    """One side of a same-slot amount conflict: the claim plus its verified sentence citation."""

    claim: AmountClaim
    grounded: bool
    citation: CitationSpan | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim.to_dict(),
            "grounded": self.grounded,
            "citation": self.citation.to_dict() if self.citation is not None else None,
        }


@dataclasses.dataclass(frozen=True)
class SubjectAmountConflict:
    """A same-subject, same-metric, same-unit disagreement across >=2 valid revisions."""

    conflict_id: str
    subject_code: str
    metric: str
    metric_label: str
    unit: str
    currency: str | None
    distinct_values: tuple[str, ...]
    sides: tuple[AmountConflictSide, ...]
    adjudication: str = "ESCALATE_MANUAL_REVIEW"

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "subject_code": self.subject_code,
            "metric": self.metric,
            "metric_label": self.metric_label,
            "unit": self.unit,
            "currency": self.currency,
            "distinct_values": list(self.distinct_values),
            "adjudication": self.adjudication,
            "sides": [side.to_dict() for side in self.sides],
        }


@dataclasses.dataclass(frozen=True)
class ConflictAdjudication:
    """System ruling on the multi-segment verification caliber for one inquiry."""

    review_mode: str
    decision: str
    policy_action: str
    policy_code: str
    subject_codes: tuple[str, ...]
    scanned_revision_ids: tuple[str, ...]
    scanned_segment_count: int
    conflict_count: int
    conflicts: tuple[SubjectAmountConflict, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "review_mode": self.review_mode,
            "decision": self.decision,
            "policy_action": self.policy_action,
            "policy_code": self.policy_code,
            "subject_codes": list(self.subject_codes),
            "scanned_revision_ids": list(self.scanned_revision_ids),
            "scanned_segment_count": self.scanned_segment_count,
            "conflict_count": self.conflict_count,
            "conflicts": [c.to_dict() for c in self.conflicts],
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
    adjudication: ConflictAdjudication | None = None

    @property
    def conflicts(self) -> tuple[SubjectAmountConflict, ...]:
        """All adjudicated same-subject amount conflicts (empty on the legacy fast path)."""
        return self.adjudication.conflicts if self.adjudication is not None else ()

    @property
    def conflict_detected(self) -> bool:
        return bool(self.conflicts)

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
            "adjudication": self.adjudication.to_dict() if self.adjudication is not None else None,
        }
