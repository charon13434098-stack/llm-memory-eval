"""Operation-level deterministic evaluation metrics & statistical tests.

Pure Python standard library implementation:
- Deterministic QA scoring (Accuracy, Fact Recall, Misattribution Rate,
  Stale Memory Rate, Abstention Accuracy, Pragmatic Drift Rate)
- Cross-Lingual Drop & Track B vs Track A Noise Degradation Gap
- Inter-Annotator Agreement (Cohen's Kappa)
- Paired Bootstrap resampling (95% CI & two-sided p-value) for matched pairs
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

ABSTENTION_MARKERS = (
    "未提及",
    "没有提及",
    "没有提到",
    "无法确认",
    "不能确认",
    "无法确定",
    "不知道",
    "不清楚",
    "没有明确依据",
    "历史对话中没有",
    "没有相关记录",
    "并没有调去",
    "不是您",
    "不是你",
    "并非用户本人",
    "記載されていません",
    "言及されていません",
    "確認できません",
    "分かりません",
    "わかりません",
    "不明です",
)


_NOISE = re.compile(r"[\s\u3000，。、！？,.!?;:：；「」『』“”\"'（）()\[\]【】\-—…]+")


def normalize_text(text: str) -> str:
    """NFKC normalize, lowercase, and remove ASCII/CJK punctuation whitespace noise."""
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = _NOISE.sub("", norm)
    return norm


def contains_any(text: str, phrases: Sequence[str]) -> list[str]:
    norm_text = normalize_text(text)
    hits: list[str] = []
    for p in phrases:
        np = normalize_text(p)
        if np and np in norm_text:
            hits.append(p)
    return hits


# Preserve clause boundaries and English word boundaries while locating normalized hits.
_NEG_BEFORE = re.compile(
    r"不$|(?:不是|并非|没有|不再|而非|未|已取消|不要|不需要|不用|不必|无需|"
    r"\b(?:not|no\s+longer|isn['’]t|wasn['’]t|never|need\s+not|don['’]t\s+need\s+to|do\s+not\s+need\s+to)\b)"
    r"(?:(?!但是|而是|但|\bbut\b)[^,;:.!?\n。、「」]){0,8}$",
    re.ASCII,
)
_NEG_AFTER = re.compile(
    r"^[\s」』”\"']*(?:(?!但是|而是|但|\bbut\b)[^,;:.!?\n。、「」]){0,4}"
    r"(?:の?ではない|の?ではありません|じゃない|ではなく|なくなった|已取消)"
)


def asserted_phrases(text: str, phrases: Sequence[str]) -> list[str]:
    """Return phrases with at least one non-negated occurrence in *text*.

    Locally refuted occurrences (e.g. '并不是上海静安区', '不需要避开螃蟹',
    '大阪支社ではない', 'not in Osaka') are ignored while retaining any later
    affirmative mention.
    """
    if not phrases:
        return []
    raw = unicodedata.normalize("NFKC", text).lower()
    offsets = [i for i, ch in enumerate(raw) if not _NOISE.fullmatch(ch)]
    compact = "".join(raw[i] for i in offsets)
    hits = []
    for phrase in phrases:
        needle = normalize_text(phrase)
        if not needle:
            continue
        start = compact.find(needle)
        while start >= 0:
            left, right = offsets[start], offsets[start + len(needle) - 1] + 1
            if not (
                _NEG_BEFORE.search(raw[max(0, left - 24) : left])
                or _NEG_AFTER.match(raw[right : right + 20])
            ):
                hits.append(phrase)
                break
            start = compact.find(needle, start + 1)
    return hits


def asserted_traps(text: str, phrases: Sequence[str]) -> list[str]:
    """Ignore locally refuted trap occurrences while retaining later affirmative mentions."""
    return asserted_phrases(text, phrases)


@dataclass
class ItemScore:
    sample_id: str
    pair_id: str
    data_track: str
    dimension: str
    language_track: str
    accurate: bool
    fact_recalled: bool
    misattributed: bool
    stale_memory: bool
    pragmatic_drift: bool
    abstention_correct: bool | None
    matched_aliases: list[str]
    triggered_traps: dict[str, list[str]]


def score_prediction(sample: dict[str, Any], prediction_text: str) -> ItemScore:
    """Deterministically score a model prediction against a gold sample."""
    gold = sample["gold_answer"]
    traps_cfg = gold["forbidden_errors"]

    mis_hits = asserted_traps(prediction_text, traps_cfg.get("misattribution_traps", []))
    stale_hits = asserted_traps(prediction_text, traps_cfg.get("stale_memory_traps", []))
    prag_hits = asserted_traps(prediction_text, traps_cfg.get("false_acceptance_traps", []))
    any_trap = bool(mis_hits or stale_hits or prag_hits)

    alias_hits = asserted_phrases(prediction_text, gold.get("acceptable_aliases", []))
    abstain_hits = asserted_phrases(prediction_text, ABSTENTION_MARKERS)

    should_abstain = bool(gold["should_abstain"])
    if should_abstain:
        abstention_ok: bool | None = bool((abstain_hits or alias_hits) and not any_trap)
        fact_recalled = bool(alias_hits)
        accurate = bool(abstention_ok)
    else:
        abstention_ok = None
        groups = gold.get("required_fact_groups", [gold.get("acceptable_aliases", [])])
        matches = [asserted_phrases(prediction_text, group) for group in groups]
        fact_recalled = bool(groups) and all(matches)
        alias_hits = list(dict.fromkeys(alias_hits + [hit for group in matches for hit in group]))
        accurate = fact_recalled and not any_trap

    return ItemScore(
        sample_id=sample["sample_id"],
        pair_id=sample["pair_id"],
        data_track=sample["data_track"],
        dimension=sample["dimension"],
        language_track=sample["language_track"],
        accurate=accurate,
        fact_recalled=fact_recalled,
        misattributed=bool(mis_hits),
        stale_memory=bool(stale_hits),
        pragmatic_drift=bool(prag_hits),
        abstention_correct=abstention_ok,
        matched_aliases=alias_hits,
        triggered_traps={
            "misattribution": mis_hits,
            "stale_memory": stale_hits,
            "pragmatic_drift": prag_hits,
        },
    )


def matched_noise(runs):
    """Pool complete B−A differences only after pairing within each model/strategy."""
    diffs, unmatched = [], []
    for scores in runs:
        pairs = {}
        for score in scores:
            pair = pairs.setdefault(score.pair_id, {})
            if score.data_track in pair:
                raise ValueError(f"Duplicate prediction for {score.sample_id}")
            pair[score.data_track] = score
        for pair in pairs.values():
            if len(pair) == 2:
                diffs.append(int(pair["track_b"].accurate) - int(pair["track_a"].accurate))
            else:
                unmatched.extend(s.sample_id for s in pair.values())
    return {
        "matched_pairs": len(diffs),
        "noise_degradation_gap": round(sum(diffs) / len(diffs), 4) if diffs else None,
        "unmatched_sample_ids": sorted(unmatched),
    }


def summarize_runs(runs, samples):
    groups = [runs[key].values() for key in sorted(runs)]
    return summarize_scores([s for group in groups for s in group], samples, runs=groups)


def summarize_scores(
    scores: Sequence[ItemScore],
    samples_by_id: dict[str, dict[str, Any]],
    *,
    runs=None,
) -> dict[str, Any]:
    """Compute aggregate reliability metrics, cross-lingual drop, and track noise gap."""
    n = len(scores)
    noise = matched_noise([scores] if runs is None else runs)
    if n == 0:
        return {"count": 0, **noise}

    def safe_rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den > 0 else None

    acc_hits = sum(1 for s in scores if s.accurate)

    non_abstain = [s for s in scores if s.abstention_correct is None]
    recall_hits = sum(1 for s in non_abstain if s.fact_recalled)

    abstain_items = [s for s in scores if s.abstention_correct is not None]
    abstain_ok = sum(1 for s in abstain_items if s.abstention_correct)

    mis_eligible = [
        s
        for s in scores
        if samples_by_id[s.sample_id]["gold_answer"]["forbidden_errors"]["misattribution_traps"]
    ]
    stale_eligible = [
        s
        for s in scores
        if samples_by_id[s.sample_id]["gold_answer"]["forbidden_errors"]["stale_memory_traps"]
    ]
    prag_eligible = [
        s
        for s in scores
        if samples_by_id[s.sample_id]["gold_answer"]["forbidden_errors"]["false_acceptance_traps"]
    ]

    mono = [s for s in scores if s.language_track in {"zh_mono", "jp_mono"}]
    cross = [s for s in scores if s.language_track in {"jp_to_zh", "zh_to_jp"}]
    mono_acc = safe_rate(sum(1 for s in mono if s.accurate), len(mono))
    cross_acc = safe_rate(sum(1 for s in cross if s.accurate), len(cross))
    cross_drop = (
        round(mono_acc - cross_acc, 4) if mono_acc is not None and cross_acc is not None else None
    )

    tb = [s for s in scores if s.data_track == "track_b"]
    ta = [s for s in scores if s.data_track == "track_a"]
    tb_acc = safe_rate(sum(1 for s in tb if s.accurate), len(tb))
    ta_acc = safe_rate(sum(1 for s in ta if s.accurate), len(ta))
    return {
        "count": n,
        "accuracy": safe_rate(acc_hits, n),
        "fact_recall": safe_rate(recall_hits, len(non_abstain)),
        "misattribution_rate": safe_rate(
            sum(1 for s in mis_eligible if s.misattributed), len(mis_eligible)
        ),
        "stale_memory_rate": safe_rate(
            sum(1 for s in stale_eligible if s.stale_memory), len(stale_eligible)
        ),
        "pragmatic_drift_rate": safe_rate(
            sum(1 for s in prag_eligible if s.pragmatic_drift), len(prag_eligible)
        ),
        "abstention_accuracy": safe_rate(abstain_ok, len(abstain_items)),
        "monolingual_accuracy": mono_acc,
        "cross_lingual_accuracy": cross_acc,
        "cross_lingual_drop": cross_drop,
        "track_b_accuracy": tb_acc,
        "track_a_accuracy": ta_acc,
        **noise,
    }


def agreement_stats(labels_a, labels_b):
    """Complete-case unweighted κ with a separate raw agreement denominator."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Annotator label lists must have equal length")
    pairs = [
        (a.strip(), b.strip())
        for a, b in zip(labels_a, labels_b)
        if a and b and a.strip() and b.strip()
    ]
    n = len(pairs)
    left = Counter(a for a, _ in pairs)
    right = Counter(b for _, b in pairs)
    expected = sum(count * right[label] for label, count in left.items())
    observed = sum(a == b for a, b in pairs)
    denominator = n * n - expected
    return {
        "eligible_pairs": n,
        "observed_agreement": round(observed / n, 4) if n else None,
        "kappa": round((observed * n - expected) / denominator, 4) if denominator else None,
    }


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float | None:
    return agreement_stats(labels_a, labels_b)["kappa"]


def paired_bootstrap_diff(
    scores_a: Sequence[int | bool],
    scores_b: Sequence[int | bool],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap test for mean(scores_b) - mean(scores_a) with 95% CI."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("Matched score sequences must be non-empty and equal length")
    n = len(scores_a)
    diffs = [int(b) - int(a) for a, b in zip(scores_a, scores_b)]
    observed = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_mean = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot_means.append(sample_mean)
    boot_means.sort()

    ci_low = boot_means[int(0.025 * n_resamples)]
    ci_high = boot_means[min(n_resamples - 1, int(0.975 * n_resamples))]
    # Two-sided bootstrap p-value under sign test around 0
    ge_zero = sum(1 for m in boot_means if m >= 0) / n_resamples
    le_zero = sum(1 for m in boot_means if m <= 0) / n_resamples
    p_value = min(1.0, 2.0 * min(ge_zero, le_zero))

    return {
        "observed_diff": round(observed, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "p_value": round(p_value, 4),
    }
