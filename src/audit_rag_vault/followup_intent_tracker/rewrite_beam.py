"""Length-normalized repeat-blocked beam search and Viterbi-constrained BIO slot tagger."""

from __future__ import annotations

import math
import re
from typing import Sequence

from .contracts import BeamCandidate, BeamRewriteConfig, IntentSlotSpan

_SUBJECT_RE = re.compile(r"(?<![#\w.-])\d{4}\.\d{2}(?:[-/][A-Za-z0-9]{2,8})?\b")
_PERIOD_RE = re.compile(r"(?:20\d{2}年(?:\d{1,2}月)?|超期\d+天|库龄超过\d+天|Q[1-4])")
_PRONOUN_TRIGGERS = ("该科目", "上述", "这笔", "该底稿", "这个差异", "它", "上一笔", "同期", "前述")
_TOPIC_LEXICON = (
    "应收账款", "坏账计提", "坏账准备", "函证余额", "补提金额", "应付账款",
    "跨期", "暂估", "少计负债", "银行存款", "资金池", "关联方", "票据贴现",
    "存货跌价", "库龄", "呆滞料", "采购招标", "围标", "主营业务收入", "截止测试",
)
_ENTITY_LEXICON = ("华东区", "华东大区", "晟泰控股", "Robotics", "GmbH", "冷链配件", "财务总监")

BIO_TAGS = ("O", "B-SUBJ", "I-SUBJ", "B-TOPIC", "I-TOPIC", "B-PERIOD", "I-PERIOD")
_NEG_INF = -1e9


def is_legal_bio_transition(prev_tag: str, next_tag: str) -> bool:
    """Enforce strict BIO label transition legality: I-X may only follow B-X or I-X."""
    if next_tag == "O" or next_tag.startswith("B-"):
        return True
    if next_tag.startswith("I-"):
        suffix = next_tag[2:]
        return prev_tag in {f"B-{suffix}", f"I-{suffix}"}
    return False


def verify_bio_sequence(tags: Sequence[str]) -> bool:
    """Check that an entire BIO tag sequence contains zero illegal transitions."""
    prev = "O"
    for tag in tags:
        if tag not in BIO_TAGS:
            return False
        if not is_legal_bio_transition(prev, tag):
            return False
        prev = tag
    return True


def _segment_utterance_units(utterance: str) -> list[str]:
    """Segment Chinese/English utterance into domain terms preserving accounting codes."""
    units: list[str] = []
    pos = 0
    n = len(utterance)
    while pos < n:
        sub_m = _SUBJECT_RE.match(utterance, pos)
        if sub_m:
            units.append(sub_m.group(0))
            pos = sub_m.end()
            continue
        per_m = _PERIOD_RE.match(utterance, pos)
        if per_m:
            units.append(per_m.group(0))
            pos = per_m.end()
            continue
        matched_lex = None
        for lex in _TOPIC_LEXICON + _ENTITY_LEXICON:
            if utterance.startswith(lex, pos):
                matched_lex = lex
                break
        if matched_lex:
            units.append(matched_lex)
            pos += len(matched_lex)
            continue
        ch = utterance[pos]
        if ch.isspace() or ch in "，。？！、：；,.?!()（）":
            pos += 1
            continue
        if ch.isascii() and ch.isalnum():
            end = pos + 1
            while end < n and utterance[end].isascii() and (utterance[end].isalnum() or utterance[end] in "-_."):
                end += 1
            units.append(utterance[pos:end])
            pos = end
            continue
        end = min(n, pos + 2)
        if end < n and utterance[pos + 1] in "，。？！、：； ":
            end = pos + 1
        units.append(utterance[pos:end])
        pos = end
    return units


def _emission_scores_for_unit(unit: str) -> dict[str, float]:
    scores = {tag: -2.0 for tag in BIO_TAGS}
    scores["O"] = 0.4
    if _SUBJECT_RE.fullmatch(unit):
        scores["B-SUBJ"] = 3.8
        scores["I-SUBJ"] = 1.6
    elif unit in _TOPIC_LEXICON or unit in _ENTITY_LEXICON:
        scores["B-TOPIC"] = 3.2
        scores["I-TOPIC"] = 1.4
    elif _PERIOD_RE.fullmatch(unit):
        scores["B-PERIOD"] = 3.0
        scores["I-PERIOD"] = 1.2
    elif unit in {"比例", "金额", "余额", "名称", "异常", "结论", "差异"}:
        scores["I-TOPIC"] = 2.1
        scores["B-TOPIC"] = 1.2
    return scores


def viterbi_decode_bio(
    units: Sequence[str],
    emission_override: Sequence[dict[str, float]] | None = None,
) -> list[str]:
    """Decode optimal legal BIO tag sequence with hard -inf mask on illegal transitions."""
    if not units:
        return []
    emissions = (
        list(emission_override)
        if emission_override is not None
        else [_emission_scores_for_unit(u) for u in units]
    )
    dp: list[dict[str, float]] = []
    backptr: list[dict[str, str]] = []

    first_row: dict[str, float] = {}
    first_bp: dict[str, str] = {}
    for tag in BIO_TAGS:
        if is_legal_bio_transition("O", tag):
            first_row[tag] = emissions[0].get(tag, -3.0)
        else:
            first_row[tag] = _NEG_INF
        first_bp[tag] = "O"
    dp.append(first_row)
    backptr.append(first_bp)

    for t in range(1, len(units)):
        cur_row: dict[str, float] = {}
        cur_bp: dict[str, str] = {}
        for tag in BIO_TAGS:
            best_score = _NEG_INF
            best_prev = "O"
            emit = emissions[t].get(tag, -3.0)
            for prev_tag in BIO_TAGS:
                if not is_legal_bio_transition(prev_tag, tag):
                    continue
                trans_bonus = 0.25 if prev_tag != "O" and tag.startswith("I-") else 0.0
                cand = dp[t - 1][prev_tag] + trans_bonus + emit
                if cand > best_score:
                    best_score = cand
                    best_prev = prev_tag
            cur_row[tag] = best_score
            cur_bp[tag] = best_prev
        dp.append(cur_row)
        backptr.append(cur_bp)

    best_last = max(BIO_TAGS, key=lambda tag: dp[-1][tag])
    decoded = [best_last]
    for t in range(len(units) - 1, 0, -1):
        decoded.append(backptr[t][decoded[-1]])
    decoded.reverse()
    return decoded


def extract_slots_from_bio(units: Sequence[str], tags: Sequence[str]) -> list[IntentSlotSpan]:
    """Group contiguous B-X / I-X sequences into structured IntentSlotSpan objects."""
    spans: list[IntentSlotSpan] = []
    cur_type: str | None = None
    cur_tokens: list[str] = []
    cur_tags: list[str] = []

    def flush() -> None:
        nonlocal cur_type, cur_tokens, cur_tags
        if cur_type and cur_tokens:
            spans.append(
                IntentSlotSpan(
                    slot_type=cur_type,
                    value="".join(cur_tokens),
                    bio_tags=tuple(cur_tags),
                )
            )
        cur_type = None
        cur_tokens = []
        cur_tags = []

    for unit, tag in zip(units, tags):
        if tag.startswith("B-"):
            flush()
            cur_type = tag[2:]
            cur_tokens = [unit]
            cur_tags = [tag]
        elif tag.startswith("I-") and cur_type == tag[2:]:
            cur_tokens.append(unit)
            cur_tags.append(tag)
        else:
            flush()
    flush()
    return spans


def has_repeated_ngram(sequence: Sequence[str], ngram_size: int) -> bool:
    """Return True if appending the tail creates a duplicate n-gram or consecutive repetition."""
    if ngram_size <= 0 or len(sequence) < ngram_size:
        return False
    if len(sequence) >= 2 and sequence[-1] == sequence[-2]:
        return True
    if len(sequence) < ngram_size + 1:
        return False
    seen: set[tuple[str, ...]] = set()
    for i in range(len(sequence) - ngram_size + 1):
        gram = tuple(sequence[i : i + ngram_size])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def wu_length_penalty(seq_len: int, alpha: float) -> float:
    """Google NMT / Wu length penalty ((5 + L) / 6)^alpha to counter short-sequence bias."""
    return ((5.0 + max(1, seq_len)) / 6.0) ** alpha


def run_length_normalized_beam_rewrite(
    term_log_probs: Sequence[tuple[str, float]],
    config: BeamRewriteConfig,
) -> list[BeamCandidate]:
    """Beam search over candidate rewrite terms with length normalization & n-gram blocking."""
    config.validate()
    if not term_log_probs:
        return []

    deduped_pool: list[tuple[str, float]] = []
    seen_terms: set[str] = set()
    for term, lp in term_log_probs:
        cleaned = term.strip()
        if not cleaned or cleaned in seen_terms:
            continue
        seen_terms.add(cleaned)
        deduped_pool.append((cleaned, min(-0.02, float(lp))))

    if not deduped_pool:
        return []

    target_steps = min(config.max_terms, len(deduped_pool))
    min_steps = min(config.min_rewrite_terms, target_steps)
    beam: list[tuple[tuple[str, ...], float, int]] = [((), 0.0, 0)]
    finished: list[BeamCandidate] = []

    for step in range(1, target_steps + 1):
        next_beam: list[tuple[tuple[str, ...], float, int]] = []
        for seq, raw_lp, blocked in beam:
            expanded = 0
            for term, term_lp in deduped_pool:
                cand_seq = seq + (term,)
                if term in seq or has_repeated_ngram(cand_seq, config.no_repeat_ngram_size):
                    blocked += 1
                    continue
                order_bonus = -0.04 * abs(len(seq) - deduped_pool.index((term, term_lp)))
                new_lp = raw_lp + term_lp + order_bonus
                next_beam.append((cand_seq, new_lp, blocked))
                expanded += 1
                if expanded >= config.beam_width + 2:
                    break

        if not next_beam:
            break

        def norm_key(item: tuple[tuple[str, ...], float, int]) -> float:
            seq_i, lp_i, _ = item
            # Positive log-shifted gain per step divided by Wu length penalty prevents short-string collapse
            shifted = lp_i + 1.15 * len(seq_i)
            return shifted / wu_length_penalty(len(seq_i), config.length_penalty_alpha)

        next_beam.sort(key=norm_key, reverse=True)
        beam = next_beam[: config.beam_width]

        if step >= min_steps:
            for seq_i, lp_i, blk_i in beam:
                score = (lp_i + 1.15 * len(seq_i)) / wu_length_penalty(
                    len(seq_i), config.length_penalty_alpha
                )
                finished.append(
                    BeamCandidate(
                        terms=seq_i,
                        raw_log_prob=lp_i,
                        normalized_score=score,
                        blocked_repeats=blk_i,
                    )
                )

    if not finished:
        for seq_i, lp_i, blk_i in beam:
            if not seq_i:
                continue
            score = (lp_i + 1.15 * len(seq_i)) / wu_length_penalty(
                len(seq_i), config.length_penalty_alpha
            )
            finished.append(
                BeamCandidate(
                    terms=seq_i,
                    raw_log_prob=lp_i,
                    normalized_score=score,
                    blocked_repeats=blk_i,
                )
            )

    best_by_seq: dict[tuple[str, ...], BeamCandidate] = {}
    for cand in finished:
        prev = best_by_seq.get(cand.terms)
        if prev is None or cand.normalized_score > prev.normalized_score:
            best_by_seq[cand.terms] = cand
    ranked = sorted(best_by_seq.values(), key=lambda c: c.normalized_score, reverse=True)
    return ranked[: config.beam_width]


def detect_coreference_trigger(utterance: str) -> bool:
    return any(trigger in utterance for trigger in _PRONOUN_TRIGGERS)


def segment_for_bio(utterance: str) -> list[str]:
    return _segment_utterance_units(utterance)


def log_softmax_scores(raw_scores: Sequence[float]) -> list[float]:
    if not raw_scores:
        return []
    m = max(raw_scores)
    exps = [math.exp(x - m) for x in raw_scores]
    denom = sum(exps) or 1.0
    return [math.log(max(e / denom, 1e-12)) for e in exps]
