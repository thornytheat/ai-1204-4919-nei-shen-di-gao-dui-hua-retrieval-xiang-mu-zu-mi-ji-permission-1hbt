"""Deterministic multi-segment amount conflict detection and system adjudication caliber.

The verification entry historically synthesized only the highest-RRF segment
(``retrieval.hits[0]``).  When the same audit subject is covered by two still-valid,
authorized workpapers whose figures disagree, a top-score-only answer can silently hide the
other amount from the first reviewer.  This module implements the bounded "parallel review only
when needed" caliber:

1. candidate quantitative assertions are extracted from the returned segments with exact raw
   ``[start, end)`` offsets (fullwidth digits/punctuation supported via NFKC value parsing);
2. assertions are aligned by ``(subject_code, metric, unit/currency)`` so a balance is never
   compared with a provision ratio merely because both are numbers in the same document;
3. a slot with >=2 distinct revisions and >=2 distinct normalized values is a
   :class:`SubjectAmountConflict`;
4. the policy ruling is ``ESCALATE_MANUAL_REVIEW`` (default -> explicit conflict abstention with
   every side cited) or ``FLAG_ALL`` (answer retained with a conflict flag).

The detector is pure and deterministic; it never drops a conflicting side.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from audit_rag_vault.core import compute_stable_digest

from .contracts import (
    AmountClaim,
    AmountConflictSide,
    ConflictAdjudication,
    CitationSpan,
    SentenceVerification,
    SubjectAmountConflict,
    VerificationConfig,
)
from .grounding_calibrator import _SUBJECT_RE

# Numeric run grammar: fullwidth/ASCII digits with grouped separators and optional decimal part.
_NUMBER_RUN_RE = re.compile(
    r"[0-9０-９]+(?:[,，][0-9０-９]{3})*(?:[.．][0-9０-９]+)?"
    r"|[0-9０-９]+[.．][0-9０-９]+"
)
_SUBJECT_SPAN_RE = re.compile(_SUBJECT_RE.pattern)
_ISO_DATE_RE = re.compile(
    r"[0-9０-９]{4}\s*[-年/．.]\s*[0-9０-９]{1,2}\s*[-月/．.]\s*[0-9０-９]{1,2}\s*日?"
)

_CURRENCY_MARKERS = {"￥": "CNY", "¥": "CNY", "$": "USD", "€": "EUR"}
_CURRENCY_CODES = (
    ("RMB", "CNY"),
    ("CNY", "CNY"),
    ("人民币", "CNY"),
    ("USD", "USD"),
    ("EUR", "EUR"),
    ("欧元", "EUR"),
)

# Ordered metric classification rules for money assertions (specific phrases first).
_MONEY_METRIC_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("fraud_amount", "舞弊/贴现/套现金额", ("无真实贸易", "商业承兑汇票贴现", "票据贴现", "贴现", "套现", "舞弊")),
    ("adjustment_amount", "审计调整/跨期少计金额", ("跨期少计", "跨期", "少计负债", "少计", "调整分录", "审计调整", "调整负债", "延迟至")),
    ("bad_debt_provision", "坏账/跌价准备计提金额", ("补提准备", "补提金额", "补提", "坏账准备", "计提坏账", "坏账计提", "计提金额", "跌价准备", "存货跌价")),
    ("inventory_provision", "存货跌价准备", ("跌价准备",)),
    ("stale_balance", "呆滞/库龄余额", ("呆滞料", "呆滞", "库龄", "超过365天")),
    ("overdue_balance", "超期/逾期应收金额", ("超期90天", "超期", "逾期", "90天", "账龄")),
    ("contract_amount", "合同额", ("合同额", "合同金额", "涉及合同")),
    ("cash_balance", "资金/银行存款余额", ("资金池", "银行存款", "专户", "资金归集")),
    ("confirmed_balance", "函证/确认余额", ("函证回函确认余额", "函证确认余额", "回函确认余额", "函证余额", "回函余额", "确认余额", "函证", "回函", "余额")),
    ("stated_amount", "未分类金额", ("金额", "合计", "余额")),
)

# Ordered rules for percentage assertions.
_PERCENT_METRIC_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("provision_ratio", "坏账计提比例", ("坏账计提比例", "坏账比例", "计提比例", "计提率", "坏账计提", "计提")),
    ("coverage_rate", "覆盖率/相符率", ("覆盖率", "相符率", "账实相符")),
    ("generic_percentage", "未分类百分比", ("比例", "比率", "率")),
)


def _normalize_number_surface(surface: str) -> tuple[str, float]:
    nfkc = unicodedata.normalize("NFKC", surface)
    cleaned = nfkc.replace(",", "").replace("，", "").replace(" ", "")
    cleaned = cleaned.rstrip(".．")
    try:
        value = float(cleaned)
    except ValueError:
        value = 0.0
    return cleaned, value


def _masked_intervals(raw_text: str) -> list[tuple[int, int]]:
    """Intervals that must not be treated as amounts: subject codes and calendar dates."""
    intervals: list[tuple[int, int]] = []
    for pattern in (_SUBJECT_SPAN_RE, _ISO_DATE_RE):
        for match in pattern.finditer(raw_text):
            intervals.append((match.start(), match.end()))
    return intervals


def _overlaps_any(start: int, end: int, intervals: Sequence[tuple[int, int]]) -> bool:
    return any(start < iv_end and end > iv_start for iv_start, iv_end in intervals)


def _resolve_currency(raw_text: str, start: int, end: int) -> str | None:
    prefix = raw_text[max(0, start - 4) : start]
    for marker, code in _CURRENCY_MARKERS.items():
        if marker in prefix:
            return code
    suffix = raw_text[end : end + 12]
    for token, code in _CURRENCY_CODES:
        if token in suffix:
            return code
    prefix_wide = raw_text[max(0, start - 12) : start]
    for token, code in _CURRENCY_CODES:
        if token in prefix_wide:
            return code
    return None


def _classify_metric(context: str, is_percent: bool) -> tuple[str, str]:
    rules = _PERCENT_METRIC_RULES if is_percent else _MONEY_METRIC_RULES
    for metric, label, keywords in rules:
        if any(keyword in context for keyword in keywords):
            return metric, label
    return ("generic_percentage" if is_percent else "stated_amount"), (
        "未分类百分比" if is_percent else "未分类金额"
    )


_CLAUSE_BOUNDARIES = frozenset("，,。.．；;：:！？!?\n\t")


def _clause_context(raw_text: str, start: int, end: int) -> str:
    """Return the comma/sentence clause containing a numeric span (metric phrase precedes amount).

    Bounding the context to the clause prevents a figure from being classified by a metric phrase
    in a neighbouring clause (e.g. a balance followed later by a bad-debt ratio).
    """
    left = start
    while left > 0 and raw_text[left - 1] not in _CLAUSE_BOUNDARIES:
        left -= 1
    right = end
    while right < len(raw_text) and raw_text[right] not in _CLAUSE_BOUNDARIES:
        right += 1
    return raw_text[left:right].strip()


def extract_amount_claims(
    raw_text: str,
    *,
    subject_code: str,
    revision_id: str,
    workpaper_id: str,
    chunk_id: str,
    chunk_char_start: int = 0,
) -> list[AmountClaim]:
    """Extract cue-backed quantitative claims from one returned segment with revision-doc offsets.

    Only literals carrying an explicit quantitative cue (currency marker/code, percent sign,
    unit suffix, or thousands grouping) are returned, which keeps subject codes, years, and
    plain ordinals out of conflict comparison.
    """
    masked = _masked_intervals(raw_text)
    claims: list[AmountClaim] = []
    for match in _NUMBER_RUN_RE.finditer(raw_text):
        num_start, num_end = match.start(), match.end()
        if _overlaps_any(num_start, num_end, masked):
            continue
        surface = match.group(0)
        suffix = raw_text[num_end : num_end + 2]
        is_percent = suffix.startswith("%") or suffix.startswith("％")
        unit: str | None
        if is_percent:
            unit = "%"
            value_end = num_end
        else:
            if suffix.startswith("万元"):
                unit = "CNY_WAN"
                value_end = num_end + 2
            elif suffix.startswith("万"):
                unit = "CNY_WAN"
                value_end = num_end + 1
            elif suffix.startswith("元"):
                unit = "CNY"
                value_end = num_end + 1
            else:
                unit = None  # type: ignore[assignment]
                value_end = num_end
        currency = None if is_percent else _resolve_currency(raw_text, num_start, num_end)
        grouped = ("," in surface or "，" in surface) and re.search(
            r"[,，][0-9０-９]{3}", surface
        ) is not None
        has_cue = is_percent or currency is not None or unit is not None or grouped
        if not has_cue:
            continue
        normalized_text, value = _normalize_number_surface(surface)
        if unit == "CNY_WAN":
            value *= 10000.0
            normalized_text = f"{value:.2f}".rstrip("0").rstrip(".")
            unit_key = "CNY"
        elif is_percent:
            unit_key = "%"
        else:
            unit_key = currency or "UNKNOWN_CURRENCY"
        context = _clause_context(raw_text, num_start, num_end)
        metric, metric_label = _classify_metric(context, is_percent)
        # For money claims the grouping unit is the currency; for percents it is "%".
        claim_unit = unit_key if not is_percent else "%"
        claims.append(
            AmountClaim(
                subject_code=subject_code.lower(),
                metric=metric,
                metric_label=metric_label,
                unit=claim_unit,
                currency=None if is_percent else (currency or "UNKNOWN_CURRENCY"),
                amount_raw=raw_text[num_start:value_end],
                amount_value=value,
                amount_normalized=normalized_text,
                is_percent=is_percent,
                revision_id=revision_id,
                workpaper_id=workpaper_id,
                chunk_id=chunk_id,
                char_start=chunk_char_start + num_start,
                char_end=chunk_char_start + value_end,
                context=context.strip(),
            )
        )
    return claims


def _values_equivalent(a: float, b: float, relative_tolerance: float) -> bool:
    if abs(a - b) <= 1e-6:
        return True
    scale = max(abs(a), abs(b), 1.0)
    return abs(a - b) <= relative_tolerance * scale


def _attach_citation(
    claim: AmountClaim,
    rows: Sequence[SentenceVerification],
) -> CitationSpan | None:
    for row in rows:
        for citation in row.citations:
            if citation.revision_id != claim.revision_id:
                continue
            if citation.char_start <= claim.char_start and claim.char_end <= citation.char_end:
                return citation
    return None


def detect_subject_amount_conflicts(
    *,
    query_subject_codes: Sequence[str],
    scope_hits: Sequence,
    raw_revision_contents: dict[str, str],
    verified_rows: Sequence[SentenceVerification],
    config: VerificationConfig,
) -> tuple[tuple[SubjectAmountConflict, ...], tuple[str, ...], int]:
    """Align claims per subject/metric/unit and return conflicts plus scan telemetry.

    Returns ``(conflicts, scanned_revision_ids, scanned_segment_count)``.
    """
    code_filter = {code.lower() for code in query_subject_codes}
    scanned_rev_ids: list[str] = []
    claims_by_slot: dict[tuple[str, str, str], list[AmountClaim]] = {}

    for hit in scope_hits:
        hit_codes = {code.lower() for code in getattr(hit, "subject_codes", ())}
        matched_codes = code_filter & hit_codes if code_filter else hit_codes
        if not matched_codes:
            continue
        if hit.revision_id not in scanned_rev_ids:
            scanned_rev_ids.append(hit.revision_id)
        for code in sorted(matched_codes):
            claims = extract_amount_claims(
                hit.raw_text,
                subject_code=code,
                revision_id=hit.revision_id,
                workpaper_id=hit.workpaper_id,
                chunk_id=hit.chunk_id,
                chunk_char_start=hit.char_start,
            )
            for claim in claims:
                slot = (claim.subject_code, claim.metric, claim.unit)
                claims_by_slot.setdefault(slot, []).append(claim)

    conflicts: list[SubjectAmountConflict] = []
    for slot, claims in sorted(claims_by_slot.items()):
        # Deduplicate repeated assertions of the same value within one revision.
        per_rev: dict[str, AmountClaim] = {}
        for claim in claims:
            existing = per_rev.get(claim.revision_id)
            if existing is None or claim.amount_value != existing.amount_value:
                per_rev.setdefault(claim.revision_id, claim)
        distinct_revs = sorted(per_rev)
        values = sorted({round(c.amount_value, 2) for c in per_rev.values()})
        conflicting = False
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                if not _values_equivalent(
                    values[i], values[j], config.amount_conflict_relative_tolerance
                ):
                    conflicting = True
        if len(distinct_revs) < 2 or not conflicting:
            continue

        sides: list[AmountConflictSide] = []
        value_labels: set[str] = set()
        for rev_id in distinct_revs:
            claim = per_rev[rev_id]
            citation = _attach_citation(claim, verified_rows)
            sides.append(
                AmountConflictSide(
                    claim=claim,
                    grounded=citation is not None and citation.verbatim_verified,
                    citation=citation,
                )
            )
            value_labels.add(claim.amount_normalized)
        conflict_key = compute_stable_digest(
            {
                "slot": slot,
                "values": sorted(value_labels),
                "revisions": distinct_revs,
            }
        )[:12]
        conflicts.append(
            SubjectAmountConflict(
                conflict_id=f"CFL-{conflict_key.upper()}",
                subject_code=slot[0],
                metric=slot[1],
                metric_label=sides[0].claim.metric_label,
                unit=slot[2],
                currency=sides[0].claim.currency,
                distinct_values=tuple(sorted(value_labels)),
                sides=tuple(sides),
            )
        )

    segment_count = len(verified_rows)
    return tuple(conflicts), tuple(scanned_rev_ids), segment_count


def build_adjudication(
    *,
    review_mode: str,
    policy: str,
    subject_codes: Sequence[str],
    scanned_revision_ids: Sequence[str],
    scanned_segment_count: int,
    conflicts: Sequence[SubjectAmountConflict],
) -> ConflictAdjudication:
    """Assemble the deterministic ruling payload for a verification report."""
    if conflicts:
        if policy == "escalate":
            decision = "CONFLICT_ESCALATED"
            action = "explicit_conflict_abstention_with_all_sides_cited"
            policy_code = "MULTI_SEGMENT_CONFLICT_ESCALATE"
        else:
            decision = "CONFLICT_FLAGGED"
            action = "answer_retained_with_conflict_flag_for_manual_review"
            policy_code = "MULTI_SEGMENT_CONFLICT_FLAG_ALL"
    elif review_mode == "multi_segment_parallel":
        decision = "MULTI_SEGMENT_CORROBORATED"
        action = "all_in_scope_segments_agree"
        policy_code = "MULTI_SEGMENT_CORROBORATION"
    else:
        decision = "SINGLE_TOP_SEGMENT_FAST_PATH"
        action = "highest_score_segment_only_no_subject_fanout"
        policy_code = "SINGLE_TOP_SEGMENT_LEGACY"
    return ConflictAdjudication(
        review_mode=review_mode,
        decision=decision,
        policy_action=action,
        policy_code=policy_code,
        subject_codes=tuple(sorted({c.lower() for c in subject_codes})),
        scanned_revision_ids=tuple(scanned_revision_ids),
        scanned_segment_count=scanned_segment_count,
        conflict_count=len(conflicts),
        conflicts=tuple(conflicts),
    )


def format_conflict_message(conflicts: Sequence[SubjectAmountConflict]) -> str:
    """Human-readable escalation message enumerating every conflicting figure and source."""
    parts: list[str] = []
    for conflict in conflicts:
        side_desc = "；".join(
            f"{side.claim.amount_raw}"
            f"({side.claim.currency or side.claim.unit},"
            f" {side.claim.revision_id}/{side.claim.workpaper_id})"
            for side in conflict.sides
        )
        metric_label = conflict.metric_label or conflict.metric
        parts.append(
            f"科目 {conflict.subject_code} 的{metric_label}存在 {len(conflict.sides)} 份有效底稿金额不一致：{side_desc}。"
        )
    return (
        "同一科目多份在有效期内且授权可见的底稿对同一口径金额给出冲突数值，"
        "系统不默认取最高分单段、不静默略过任一金额，已并列呈证并转人工裁定："
        + " ".join(parts)
    )
