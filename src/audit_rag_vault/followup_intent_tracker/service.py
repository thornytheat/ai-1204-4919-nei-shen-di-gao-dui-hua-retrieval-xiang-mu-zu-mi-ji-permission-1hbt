"""Public service facade for multi-turn internal audit follow-up tracking and query rewriting."""

from __future__ import annotations

from typing import Sequence

from .contracts import (
    BeamRewriteConfig,
    DialogueTurn,
    RewriteResult,
    TrackerState,
)
from .rewrite_beam import (
    detect_coreference_trigger,
    extract_slots_from_bio,
    log_softmax_scores,
    run_length_normalized_beam_rewrite,
    segment_for_bio,
    verify_bio_sequence,
    viterbi_decode_bio,
)


class FollowupIntentTrackerService:
    """Maintains multi-turn auditor focus and rewrites elliptical follow-ups via beam search."""

    def __init__(self, config: BeamRewriteConfig | None = None) -> None:
        self.config = config or BeamRewriteConfig()
        self.config.validate()

    def initial_state(self, session_id: str) -> TrackerState:
        return TrackerState(session_id=session_id)

    def rewrite_turn(self, turn: DialogueTurn, state: TrackerState) -> RewriteResult:
        """Resolve follow-up pronouns from prior state, decode BIO slots, and run beam rewrite."""
        utterance = turn.utterance.strip()
        units = segment_for_bio(utterance)
        bio_tags = viterbi_decode_bio(units)
        if not verify_bio_sequence(bio_tags):
            raise RuntimeError("Viterbi decoder produced illegal BIO transition")
        slots = extract_slots_from_bio(units, bio_tags)

        turn_subjects = [s.value for s in slots if s.slot_type == "SUBJ"]
        turn_topics = [s.value for s in slots if s.slot_type == "TOPIC"]
        turn_periods = [s.value for s in slots if s.slot_type == "PERIOD"]

        needs_coref = detect_coreference_trigger(utterance) or (
            not turn_subjects and bool(state.active_subject_codes)
        )
        carried_subjects = list(state.active_subject_codes) if needs_coref and not turn_subjects else []
        carried_topics = (
            list(state.active_topics[:2])
            if needs_coref and len(turn_topics) < 2 and state.active_topics
            else []
        )

        candidate_terms: list[str] = []
        raw_weights: list[float] = []

        def push_term(term: str, weight: float) -> None:
            cleaned = term.strip()
            if not cleaned or cleaned in candidate_terms:
                return
            candidate_terms.append(cleaned)
            raw_weights.append(weight)

        for subj in turn_subjects:
            push_term(subj, 3.6)
        for subj in carried_subjects:
            push_term(subj, 3.1)
        for topic in turn_topics:
            push_term(topic, 2.8)
        for topic in carried_topics:
            push_term(topic, 2.1)
        for period in turn_periods:
            push_term(period, 2.4)
        for unit in units:
            if len(unit) >= 2 and unit not in {"请核查", "请给出", "分别是", "一下", "帮我", "查一下", "是什么"}:
                push_term(unit, 1.5)

        log_probs = log_softmax_scores(raw_weights)
        scored_pool = list(zip(candidate_terms, log_probs))
        candidates = run_length_normalized_beam_rewrite(scored_pool, self.config)
        rewritten = candidates[0].query_text if candidates else utterance

        merged_subjects = tuple(dict.fromkeys(turn_subjects + list(state.active_subject_codes)))[:3]
        merged_topics = tuple(dict.fromkeys(turn_topics + list(state.active_topics)))[:4]
        merged_periods = tuple(dict.fromkeys(turn_periods + list(state.active_periods)))[:3]

        updated = TrackerState(
            session_id=state.session_id,
            active_subject_codes=merged_subjects,
            active_topics=merged_topics,
            active_entities=state.active_entities,
            active_periods=merged_periods,
            turn_count=state.turn_count + 1,
        )
        return RewriteResult(
            original_utterance=utterance,
            rewritten_query=rewritten,
            coreference_resolved=bool(carried_subjects or carried_topics),
            bio_tag_sequence=tuple(bio_tags),
            slots=tuple(slots),
            candidates=tuple(candidates),
            updated_state=updated,
        )

    def run_dialogue(self, session_id: str, turns: Sequence[DialogueTurn]) -> list[RewriteResult]:
        """Process a full multi-turn auditor conversation sequentially."""
        state = self.initial_state(session_id)
        results: list[RewriteResult] = []
        for turn in turns:
            res = self.rewrite_turn(turn, state)
            results.append(res)
            state = res.updated_state
        return results
