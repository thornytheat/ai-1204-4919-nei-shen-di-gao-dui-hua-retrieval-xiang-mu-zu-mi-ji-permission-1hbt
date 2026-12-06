"""Dedicated unit tests for M2 followup_intent_tracker (including )."""

from __future__ import annotations

import unittest

from audit_rag_vault.followup_intent_tracker.contracts import BeamRewriteConfig, DialogueTurn
from audit_rag_vault.followup_intent_tracker.rewrite_beam import (
    has_repeated_ngram,
    run_length_normalized_beam_rewrite,
    verify_bio_sequence,
    viterbi_decode_bio,
)
from audit_rag_vault.followup_intent_tracker.service import FollowupIntentTrackerService


class TestFollowupIntentTracker(unittest.TestCase):
    def setUp(self) -> None:
        self.service = FollowupIntentTrackerService(
            BeamRewriteConfig(
                beam_width=4,
                max_terms=8,
                length_penalty_alpha=0.7,
                no_repeat_ngram_size=2,
                min_rewrite_terms=3,
            )
        )

    def test_length_normalized_beam_blocks_short_collapse_and_loops(self) -> None:
        """Length-normalized beam search avoids 1-term collapse and blocks repeat loops."""
        pool = [
            ("1122.01-RMB", -0.25),
            ("应收账款", -0.35),
            ("超期90天", -0.40),
            ("坏账计提", -0.45),
            ("补提金额", -0.55),
            ("应收账款", -0.10),  # duplicate high-prob loop bait
        ]
        cands = run_length_normalized_beam_rewrite(
            pool,
            BeamRewriteConfig(
                beam_width=4,
                max_terms=6,
                length_penalty_alpha=0.75,
                no_repeat_ngram_size=2,
                min_rewrite_terms=3,
            ),
        )
        self.assertTrue(cands)
        top = cands[0]
        self.assertGreaterEqual(len(top.terms), 3)
        self.assertEqual(len(top.terms), len(set(top.terms)))
        self.assertFalse(has_repeated_ngram(top.terms, 2))

    def test_viterbi_bio_prevents_illegal_o_to_i_transitions(self) -> None:
        """Even when emission strongly favors I-SUBJ after O, Viterbi outputs zero illegal BIO transitions."""
        units = ["请核查", "1122.01-RMB", "应收账款", "比例"]
        adversarial_emissions = [
            {"O": 5.0, "B-SUBJ": -2.0, "I-SUBJ": 9.0, "B-TOPIC": -2.0, "I-TOPIC": 9.0, "B-PERIOD": -2.0, "I-PERIOD": -2.0},
            {"O": -1.0, "B-SUBJ": 1.0, "I-SUBJ": 12.0, "B-TOPIC": -2.0, "I-TOPIC": -2.0, "B-PERIOD": -2.0, "I-PERIOD": -2.0},
            {"O": 4.0, "B-SUBJ": -2.0, "I-SUBJ": -2.0, "B-TOPIC": -1.0, "I-TOPIC": 10.0, "B-PERIOD": -2.0, "I-PERIOD": -2.0},
            {"O": -1.0, "B-SUBJ": -2.0, "I-SUBJ": -2.0, "B-TOPIC": 1.0, "I-TOPIC": 8.0, "B-PERIOD": -2.0, "I-PERIOD": -2.0},
        ]
        decoded = viterbi_decode_bio(units, emission_override=adversarial_emissions)
        self.assertTrue(verify_bio_sequence(decoded))
        self.assertFalse(decoded[0].startswith("I-"))
        for prev, curr in zip(decoded, decoded[1:]):
            if prev == "O":
                self.assertFalse(curr.startswith("I-"))

    def test_multi_turn_coreference_carries_subject_code_to_followup(self) -> None:
        turns = [
            DialogueTurn(turn_index=1, utterance="请核查科目 1122.01-RMB 华东区应收账款的最新函证余额"),
            DialogueTurn(turn_index=2, utterance="该科目超期90天未回款金额和补提金额是多少？"),
        ]
        results = self.service.run_dialogue("SES-01", turns)
        self.assertEqual(len(results), 2)
        self.assertFalse(results[0].coreference_resolved)
        self.assertTrue(results[1].coreference_resolved)
        self.assertIn("1122.01-RMB", results[1].rewritten_query)
        self.assertEqual(results[1].updated_state.turn_count, 2)

    def test_subject_switch_updates_active_focus_without_stale_mixup(self) -> None:
        turns = [
            DialogueTurn(turn_index=1, utterance="核查科目 1122.01-RMB 应收账款坏账计提"),
            DialogueTurn(turn_index=2, utterance="再查应付账款 2202.04-USD 跨期少计负债"),
        ]
        results = self.service.run_dialogue("SES-02", turns)
        self.assertIn("2202.04-USD", results[1].rewritten_query)
        self.assertEqual(results[1].updated_state.active_subject_codes[0], "2202.04-USD")

    def test_has_repeated_ngram_detects_consecutive_and_bigram_loops(self) -> None:
        self.assertTrue(has_repeated_ngram(["应收账款", "应收账款"], 2))
        self.assertTrue(has_repeated_ngram(["A", "B", "C", "A", "B"], 2))
        self.assertFalse(has_repeated_ngram(["1122.01-RMB", "应收账款", "坏账计提", "超期90天"], 2))

    def test_invalid_beam_config_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            FollowupIntentTrackerService(BeamRewriteConfig(beam_width=0))
        with self.assertRaises(ValueError):
            FollowupIntentTrackerService(BeamRewriteConfig(max_terms=2, min_rewrite_terms=4))


if __name__ == "__main__":
    unittest.main()
