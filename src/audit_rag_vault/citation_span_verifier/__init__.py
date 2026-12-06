"""Sentence-level citation span verification, temperature scaling calibration, OOD abstention,
and deterministic multi-segment amount conflict adjudication."""

from .conflict_adjudicator import (
    build_adjudication,
    detect_subject_amount_conflicts,
    extract_amount_claims,
    format_conflict_message,
)
from .contracts import (
    AmountClaim,
    AmountConflictSide,
    CalibrationMetrics,
    ConflictAdjudication,
    CitationSpan,
    SentenceVerification,
    SubjectAmountConflict,
    VerificationConfig,
    VerificationReport,
)
from .service import CitationSpanVerifierService

__all__ = [
    "AmountClaim",
    "AmountConflictSide",
    "CalibrationMetrics",
    "ConflictAdjudication",
    "CitationSpan",
    "CitationSpanVerifierService",
    "SentenceVerification",
    "SubjectAmountConflict",
    "VerificationConfig",
    "VerificationReport",
    "build_adjudication",
    "detect_subject_amount_conflicts",
    "extract_amount_claims",
    "format_conflict_message",
]
