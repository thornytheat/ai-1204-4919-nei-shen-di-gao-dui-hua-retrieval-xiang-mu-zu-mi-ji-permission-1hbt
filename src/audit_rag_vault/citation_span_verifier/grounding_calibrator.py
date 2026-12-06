"""Temperature scaling calibration, ECE measurement, OOD energy rejection, and span grounding."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Sequence

from .contracts import CalibrationMetrics

_NUM_RE = re.compile(r"[0-9０-９](?:[0-9０-９,，.．]*[0-9０-９])?%?")
_SUBJECT_RE = re.compile(r"(?<![#\w.-])\d{4}\.\d{2}(?:[-/][A-Za-z0-9]{2,8})?\b")


def stable_sigmoid(logit: float) -> float:
    """Numerically overflow-safe logistic sigmoid."""
    if logit >= 0.0:
        z = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(logit, -60.0))
    return z / (1.0 + z)


def apply_temperature_scaling(logit: float, temperature: float) -> float:
    """Convert raw confidence logit into temperature-calibrated probability."""
    t = max(1e-4, float(temperature))
    return stable_sigmoid(logit / t)


def binary_nll(logits: Sequence[float], labels: Sequence[int], temperature: float) -> float:
    """Compute mean binary cross-entropy loss under temperature scaling."""
    if not logits:
        return 0.0
    t = max(1e-4, float(temperature))
    total = 0.0
    for logit, label in zip(logits, labels):
        z = logit / t
        # log(1 + exp(z)) - y*z computed stably
        if z >= 0.0:
            loss = z + math.log1p(math.exp(-min(z, 60.0))) - label * z
        else:
            loss = math.log1p(math.exp(max(z, -60.0))) - label * z
        total += loss
    return total / len(logits)


def compute_expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    n = len(probs)
    if n == 0:
        return 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(num_bins)]
    for prob, label in zip(probs, labels):
        clamped = max(0.0, min(1.0, float(prob)))
        idx = min(num_bins - 1, int(clamped * num_bins))
        bins[idx].append((clamped, int(label)))

    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return ece


def fit_temperature_scaler(
    logits: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> CalibrationMetrics:
    """Optimize scalar temperature T > 0 to minimize NLL and reduce calibration error."""
    if len(logits) != len(labels) or not logits:
        return CalibrationMetrics(
            temperature=1.0,
            raw_ece=0.0,
            calibrated_ece=0.0,
            raw_nll=0.0,
            calibrated_nll=0.0,
            sample_count=0,
        )

    raw_probs = [apply_temperature_scaling(z, 1.0) for z in logits]
    raw_ece = compute_expected_calibration_error(raw_probs, labels, num_bins=num_bins)
    raw_nll = binary_nll(logits, labels, 1.0)

    best_t = 1.0
    best_nll = raw_nll
    # Coarse log-spaced grid search followed by golden-section refinement
    for step in range(1, 161):
        cand_t = 0.25 * (32.0 ** (step / 160.0))
        cand_nll = binary_nll(logits, labels, cand_t)
        if cand_nll < best_nll:
            best_nll = cand_nll
            best_t = cand_t

    lo = max(0.15, best_t * 0.7)
    hi = min(12.0, best_t * 1.35)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(32):
        c1 = hi - phi * (hi - lo)
        c2 = lo + phi * (hi - lo)
        if binary_nll(logits, labels, c1) < binary_nll(logits, labels, c2):
            hi = c2
        else:
            lo = c1
    best_t = 0.5 * (lo + hi)
    cal_nll = binary_nll(logits, labels, best_t)
    cal_probs = [apply_temperature_scaling(z, best_t) for z in logits]
    cal_ece = compute_expected_calibration_error(cal_probs, labels, num_bins=num_bins)

    return CalibrationMetrics(
        temperature=best_t,
        raw_ece=raw_ece,
        calibrated_ece=cal_ece,
        raw_nll=raw_nll,
        calibrated_nll=cal_nll,
        sample_count=len(logits),
    )


def compute_ood_energy(evidence_logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free-energy OOD score E(x) = -T * logsumexp(logits / T).

    Lower (more negative) energy indicates strong in-distribution support; higher energy
    near 0 or positive indicates out-of-distribution / unsupported queries.
    """
    if not evidence_logits:
        return 10.0
    t = max(1e-4, float(temperature))
    scaled = [float(z) / t for z in evidence_logits]
    m = max(scaled)
    lse = m + math.log(sum(math.exp(v - m) for v in scaled))
    return -t * lse


def extract_normalized_numbers(text: str) -> set[str]:
    """Extract normalized numeric literals (ignoring commas and fullwidth formatting)."""
    nfkc = unicodedata.normalize("NFKC", text)
    results: set[str] = set()
    for match in _NUM_RE.finditer(nfkc):
        raw = match.group(0).replace(",", "")
        if len(raw) >= 2:
            results.add(raw.rstrip("."))
    return results


def extract_subject_codes(text: str) -> set[str]:
    nfkc = unicodedata.normalize("NFKC", text)
    return {m.group(0).lower() for m in _SUBJECT_RE.finditer(nfkc)}


def compute_token_overlap(claim_terms: Sequence[str], evidence_terms: Sequence[str]) -> float:
    """Compute informative token recall of claim_terms inside evidence_terms."""
    claim_set = {t for t in claim_terms if len(t) >= 2}
    if not claim_set:
        claim_set = set(claim_terms)
    if not claim_set:
        return 0.0
    ev_set = set(evidence_terms)
    matched = sum(1 for t in claim_set if t in ev_set)
    return matched / len(claim_set)


def check_numeric_consistency(claim_text: str, evidence_text: str) -> bool:
    """Verify every quantitative figure asserted in a claim appears in the cited evidence."""
    claim_nums = extract_normalized_numbers(claim_text)
    if not claim_nums:
        return True
    evidence_nums = extract_normalized_numbers(evidence_text)
    return claim_nums.issubset(evidence_nums)


def split_audit_sentences(text: str) -> list[tuple[int, int, str]]:
    """Split text into sentences returning exact half-open [start, end) offsets in text."""
    spans: list[tuple[int, int, str]] = []
    start = 0
    n = len(text)
    for idx, ch in enumerate(text):
        if ch in "。！？；;\n":
            end = idx + 1
            seg = text[start:end].strip()
            if seg:
                lpad = text.find(seg, start, end)
                spans.append((lpad, lpad + len(seg), seg))
            start = end
    if start < n:
        seg = text[start:n].strip()
        if seg:
            lpad = text.find(seg, start, n)
            spans.append((lpad, lpad + len(seg), seg))
    return spans
