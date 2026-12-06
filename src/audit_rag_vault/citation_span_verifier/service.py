"""Public service facade for sentence-level citation verification and temperature-calibrated abstention."""

from __future__ import annotations

from typing import Mapping, Sequence

from audit_rag_vault.dual_evidence_retriever.contracts import RetrievalHit, RetrievalResponse
from audit_rag_vault.workpaper_chunk_indexer.service import WorkpaperChunkIndexerService

from .contracts import (
    CalibrationMetrics,
    CitationSpan,
    SentenceVerification,
    VerificationConfig,
    VerificationReport,
)
from .conflict_adjudicator import (
    build_adjudication,
    detect_subject_amount_conflicts,
    format_conflict_message,
)
from .grounding_calibrator import (
    apply_temperature_scaling,
    check_numeric_consistency,
    compute_ood_energy,
    compute_token_overlap,
    extract_subject_codes,
    fit_temperature_scaler,
    split_audit_sentences,
)


class CitationSpanVerifierService:
    """Verifies sentence-level citations against active authorized revisions with calibrated OOD abstention."""

    def __init__(
        self,
        config: VerificationConfig | None = None,
        indexer_service: WorkpaperChunkIndexerService | None = None,
    ) -> None:
        self.config = config or VerificationConfig()
        self.config.validate()
        self.indexer_service = indexer_service or WorkpaperChunkIndexerService()
        self._temperature = self.config.default_temperature

    @property
    def temperature(self) -> float:
        return self._temperature

    def calibrate_temperature(
        self,
        validation_logits: Sequence[float],
        validation_labels: Sequence[int],
    ) -> CalibrationMetrics:
        """Fit temperature scaling parameter on validation predictions to reduce ECE."""
        metrics = fit_temperature_scaler(validation_logits, validation_labels)
        if metrics.sample_count > 0:
            self._temperature = metrics.temperature
        return metrics

    def _compute_evidence_logit(self, hit: RetrievalHit, query_terms: Sequence[str]) -> float:
        hit_terms = [t.canonical for t in self.indexer_service.tokenize_query(hit.raw_text)]
        overlap = compute_token_overlap(query_terms, hit_terms)
        bm25_signal = min(4.0, hit.scores.lexical_bm25_raw * 0.45)
        sem_signal = max(0.0, hit.scores.semantic_cosine_raw) * 3.0
        # Uncalibrated logit intentionally sharp; temperature scaling calibrates final confidence
        return -1.85 + 2.6 * overlap + bm25_signal + sem_signal

    def _detect_targeted_refusal(
        self,
        query_text: str,
        retrieval: RetrievalResponse,
        all_revision_texts: Mapping[str, str] | None,
    ) -> tuple[str, str] | None:
        query_codes = extract_subject_codes(query_text)
        if not retrieval.hits:
            if retrieval.blocked_unauthorized_count > 0 and retrieval.eligible_chunk_count == 0:
                return (
                    "ABSTAIN_UNAUTHORIZED",
                    "当前审计师缺少有效授权窗或项目密级权限，已拒绝访问受限底稿。",
                )
            if retrieval.pruned_inactive_revision_count > 0 and retrieval.eligible_chunk_count == 0:
                return (
                    "ABSTAIN_SUPERSEDED_ONLY",
                    "目标底稿均已替代或作废，无有效现行版本可供引用。",
                )
            return ("ABSTAIN_OOD_LOW_CONFIDENCE", "未检索到与当前核查问题相关的有效现行底稿。")

        if query_codes:
            eligible_codes = {code for hit in retrieval.hits for code in hit.subject_codes}
            missing_codes = query_codes - eligible_codes
            if missing_codes and all_revision_texts:
                blocked_set = set(retrieval.blocked_revision_ids)
                pruned_set = set(retrieval.pruned_revision_ids)
                in_blocked = any(
                    missing_codes & extract_subject_codes(all_revision_texts.get(rid, ""))
                    for rid in blocked_set
                )
                if in_blocked:
                    return (
                        "ABSTAIN_UNAUTHORIZED",
                        f"请求核查科目 {', '.join(sorted(missing_codes))} 涉及更高密级或越权范围底稿，已拦截拒答。",
                    )
                in_pruned = any(
                    missing_codes & extract_subject_codes(all_revision_texts.get(rid, ""))
                    for rid in pruned_set
                )
                if in_pruned:
                    return (
                        "ABSTAIN_SUPERSEDED_ONLY",
                        f"请求核查科目 {', '.join(sorted(missing_codes))} 仅存于已替代或已作废底稿，禁止引用过期结论。",
                    )
        return None

    def verify_and_synthesize(
        self,
        query_text: str,
        retrieval: RetrievalResponse,
        raw_revision_contents: Mapping[str, str],
        candidate_sentences: Sequence[tuple[str, str, int, int]] | None = None,
    ) -> VerificationReport:
        """Verify candidate sentences (or synthesize grounded statements) against active authorized hits."""
        targeted_refusal = self._detect_targeted_refusal(query_text, retrieval, raw_revision_contents)
        if targeted_refusal is not None:
            code, message = targeted_refusal
            return VerificationReport(
                abstained=True,
                abstention_code=code,
                abstention_message=message,
                temperature=self._temperature,
                ood_energy=5.0,
                overall_calibrated_prob=0.0,
                sentences=(),
                cited_revision_ids=(),
                unauthorized_citation_attempts=0,
                inactive_citation_attempts=0,
            )

        query_terms = [t.canonical for t in self.indexer_service.tokenize_query(query_text)]
        evidence_logits = [self._compute_evidence_logit(hit, query_terms) for hit in retrieval.hits]
        ood_energy = compute_ood_energy(evidence_logits, temperature=1.0)
        top_logit = max(evidence_logits) if evidence_logits else -5.0
        overall_prob = apply_temperature_scaling(top_logit, self._temperature)

        top_hit_terms = [t.canonical for t in self.indexer_service.tokenize_query(retrieval.hits[0].raw_text)]
        top_overlap = compute_token_overlap(query_terms, top_hit_terms)
        query_codes = extract_subject_codes(query_text)
        hit_codes = {code for hit in retrieval.hits for code in hit.subject_codes}
        missing_query_code = bool(query_codes and not (query_codes & hit_codes))

        if (
            ood_energy > self.config.ood_energy_threshold
            or overall_prob < self.config.min_grounded_prob
            or top_overlap < self.config.min_token_overlap
            or missing_query_code
        ):
            return VerificationReport(
                abstained=True,
                abstention_code="ABSTAIN_OOD_LOW_CONFIDENCE",
                abstention_message="校准后证据置信度不足或问题超出授权底稿分布范围，已触发安全拒识。",
                temperature=self._temperature,
                ood_energy=ood_energy,
                overall_calibrated_prob=overall_prob,
                sentences=(),
                cited_revision_ids=(),
                unauthorized_citation_attempts=0,
                inactive_citation_attempts=0,
            )

        hits_by_rev = {hit.revision_id: hit for hit in retrieval.hits}
        blocked_set = set(retrieval.blocked_revision_ids)
        pruned_set = set(retrieval.pruned_revision_ids)

        # Tiered multi-segment caliber: keep the fast highest-score single-segment path unless the
        # query targets subject codes covered by >=2 distinct authorized active revisions, in which
        # case fan the sentence verifier out across all in-scope segments for conflict adjudication.
        if query_codes:
            code_scoped_hits = [h for h in retrieval.hits if set(h.subject_codes) & query_codes]
        else:
            code_scoped_hits = list(retrieval.hits)
        review_mode = "single_top_segment"
        scope_hits: list[RetrievalHit] = []
        if candidate_sentences is None and self.config.multi_segment_review != "never":
            distinct_revisions = {h.revision_id for h in code_scoped_hits}
            if self.config.multi_segment_review == "always" or len(distinct_revisions) >= 2:
                review_mode = "multi_segment_parallel"
                seen_revisions: set[str] = set()
                for hit in code_scoped_hits:
                    if hit.revision_id in seen_revisions:
                        continue
                    seen_revisions.add(hit.revision_id)
                    if len(seen_revisions) > self.config.max_parallel_revisions:
                        break
                    scope_hits.append(hit)

        to_verify: list[tuple[str, str, int, int]] = []
        if candidate_sentences is not None:
            to_verify = list(candidate_sentences)
        elif review_mode == "multi_segment_parallel" and scope_hits:
            for hit in scope_hits:
                raw_doc = raw_revision_contents.get(hit.revision_id, hit.raw_text)
                for rel_s, rel_e, seg_text in split_audit_sentences(hit.raw_text)[
                    : self.config.max_sentences_per_revision
                ]:
                    abs_s = hit.char_start + rel_s
                    abs_e = hit.char_start + rel_e
                    if abs_e <= len(raw_doc):
                        to_verify.append((seg_text, hit.revision_id, abs_s, abs_e))
        else:
            primary = retrieval.hits[0]
            raw_doc = raw_revision_contents.get(primary.revision_id, primary.raw_text)
            for rel_s, rel_e, seg_text in split_audit_sentences(primary.raw_text)[:3]:
                abs_s = primary.char_start + rel_s
                abs_e = primary.char_start + rel_e
                if abs_e <= len(raw_doc):
                    to_verify.append((seg_text, primary.revision_id, abs_s, abs_e))

        verified_rows: list[SentenceVerification] = []
        cited_revs: list[str] = []
        unauth_attempts = 0
        inactive_attempts = 0

        for idx, (sent_text, rev_id, span_start, span_end) in enumerate(to_verify):
            if rev_id in blocked_set:
                unauth_attempts += 1
                verified_rows.append(
                    SentenceVerification(
                        sentence_index=idx,
                        sentence_text=sent_text,
                        grounded=False,
                        raw_logit=-6.0,
                        calibrated_prob=apply_temperature_scaling(-6.0, self._temperature),
                        token_overlap=0.0,
                        numeric_consistent=False,
                        reason_code="CITATION_UNAUTHORIZED_REVISION",
                        citations=(),
                    )
                )
                continue

            if rev_id in pruned_set or rev_id not in hits_by_rev:
                inactive_attempts += 1
                verified_rows.append(
                    SentenceVerification(
                        sentence_index=idx,
                        sentence_text=sent_text,
                        grounded=False,
                        raw_logit=-6.0,
                        calibrated_prob=apply_temperature_scaling(-6.0, self._temperature),
                        token_overlap=0.0,
                        numeric_consistent=False,
                        reason_code="CITATION_INACTIVE_OR_UNRETRIEVED_REVISION",
                        citations=(),
                    )
                )
                continue

            hit = hits_by_rev[rev_id]
            raw_doc = raw_revision_contents.get(rev_id, hit.raw_text)
            quoted = raw_doc[span_start:span_end] if 0 <= span_start < span_end <= len(raw_doc) else ""
            span_check = self.indexer_service.verify_raw_span(raw_doc, span_start, span_end, quoted)
            verbatim_ok = span_check.valid and bool(quoted)

            sent_terms = [t.canonical for t in self.indexer_service.tokenize_query(sent_text)]
            quote_terms = [t.canonical for t in self.indexer_service.tokenize_query(quoted)]
            overlap = compute_token_overlap(sent_terms, quote_terms)
            num_ok = (
                check_numeric_consistency(sent_text, quoted)
                if self.config.strict_numeric_match
                else True
            )

            sent_logit = -1.5 + 3.8 * overlap + (1.2 if num_ok else -3.5) + (0.8 if verbatim_ok else -3.5)
            sent_prob = apply_temperature_scaling(sent_logit, self._temperature)
            is_grounded = (
                verbatim_ok
                and num_ok
                and overlap >= self.config.min_token_overlap
                and sent_prob >= self.config.min_grounded_prob
            )
            reason = "VERIFIED_GROUNDED"
            if not verbatim_ok:
                reason = "SPAN_OFFSET_INVALID"
            elif not num_ok:
                reason = "NUMERIC_MISMATCH"
            elif not is_grounded:
                reason = "INSUFFICIENT_EVIDENCE_OVERLAP"

            citation = CitationSpan(
                revision_id=hit.revision_id,
                workpaper_id=hit.workpaper_id,
                chunk_id=hit.chunk_id,
                char_start=span_start,
                char_end=span_end,
                quoted_raw=quoted,
                verbatim_verified=verbatim_ok,
            )
            verified_rows.append(
                SentenceVerification(
                    sentence_index=idx,
                    sentence_text=sent_text,
                    grounded=is_grounded,
                    raw_logit=sent_logit,
                    calibrated_prob=sent_prob,
                    token_overlap=overlap,
                    numeric_consistent=num_ok,
                    reason_code=reason,
                    citations=(citation,) if verbatim_ok else (),
                )
            )
            if is_grounded and hit.revision_id not in cited_revs:
                cited_revs.append(hit.revision_id)

        all_grounded = bool(verified_rows) and all(row.grounded for row in verified_rows)

        if review_mode == "multi_segment_parallel":
            adjudication_scope: Sequence[RetrievalHit] = scope_hits
        elif self.config.multi_segment_review == "never" and candidate_sentences is None:
            # Explicit legacy caliber: highest-score segment only, no cross-segment conflict scan.
            adjudication_scope = retrieval.hits[:1]
        else:
            # Candidate-sentence verification and the auto fast path still cross-check every
            # code-scoped returned revision for same-subject amount conflicts (bounded budget).
            adjudication_scope = code_scoped_hits[: self.config.max_parallel_revisions]
        conflicts, scanned_rev_ids, scanned_segment_count = detect_subject_amount_conflicts(
            query_subject_codes=tuple(query_codes),
            scope_hits=adjudication_scope,
            raw_revision_contents=raw_revision_contents,
            verified_rows=verified_rows,
            config=self.config,
        )
        if not scanned_rev_ids and retrieval.hits:
            scanned_rev_ids = (retrieval.hits[0].revision_id,)
        adjudication = build_adjudication(
            review_mode=review_mode,
            policy=self.config.on_amount_conflict,
            subject_codes=tuple(query_codes),
            scanned_revision_ids=scanned_rev_ids,
            scanned_segment_count=scanned_segment_count or len(verified_rows),
            conflicts=conflicts,
        )
        conflict_escalation = bool(
            conflicts and self.config.on_amount_conflict == "escalate"
        )

        abstained = False
        abstain_code = None
        abstain_msg = None
        if unauth_attempts > 0:
            abstained = True
            abstain_code = "ABSTAIN_UNAUTHORIZED"
            abstain_msg = "候选答复试图引用未授权密级底稿，已阻断输出。"
        elif inactive_attempts > 0:
            abstained = True
            abstain_code = "ABSTAIN_SUPERSEDED_ONLY"
            abstain_msg = "候选答复试图引用已替代或已作废底稿，已阻断输出。"
        elif conflict_escalation:
            abstained = True
            abstain_code = "ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT"
            abstain_msg = format_conflict_message(conflicts)
        elif not all_grounded:
            abstained = True
            abstain_code = "ABSTAIN_UNGROUNDED_CLAIM"
            abstain_msg = "候选答复存在数值冲突或缺少逐句原文支撑，已拒绝放行。"

        return VerificationReport(
            abstained=abstained,
            abstention_code=abstain_code,
            abstention_message=abstain_msg,
            temperature=self._temperature,
            ood_energy=ood_energy,
            overall_calibrated_prob=overall_prob,
            sentences=tuple(verified_rows),
            cited_revision_ids=tuple(cited_revs),
            unauthorized_citation_attempts=unauth_attempts,
            inactive_citation_attempts=inactive_attempts,
            adjudication=adjudication,
        )
