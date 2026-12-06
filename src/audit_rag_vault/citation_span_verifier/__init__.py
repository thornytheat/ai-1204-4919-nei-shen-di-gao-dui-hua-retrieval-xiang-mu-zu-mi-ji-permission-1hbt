"""Sentence-level citation span verification, temperature scaling calibration, and OOD abstention."""

from .contracts import (
    CalibrationMetrics,
    CitationSpan,
    SentenceVerification,
    VerificationConfig,
    VerificationReport,
)
from .service import CitationSpanVerifierService

__all__ = [
    "CalibrationMetrics",
    "CitationSpan",
    "CitationSpanVerifierService",
    "SentenceVerification",
    "VerificationConfig",
    "VerificationReport",
]
