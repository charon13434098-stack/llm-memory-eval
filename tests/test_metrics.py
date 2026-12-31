import unittest
from pathlib import Path

from ltm_eval.metrics import (
    cohens_kappa,
    paired_bootstrap_diff,
    score_prediction,
    summarize_scores,
)
from ltm_eval.schema_validator import load_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK_B = load_jsonl(REPO_ROOT / "data" / "exemplars" / "track_b_exemplars.jsonl")
TRACK_A = load_jsonl(REPO_ROOT / "data" / "exemplars" / "track_a_exemplars.jsonl")


class TestMetrics(unittest.TestCase):
    def test_stale_memory_mixed_answer_fails_accuracy(self) -> None:
        p1 = TRACK_B[0]
        # Mentions new city (上海) and 螃蟹, yet still drags in outdated "不能吃虾"
        pred = "你在上海静安区可以去附近海鲜馆，记得不能吃虾，也别碰螃蟹。"
        res = score_prediction(p1, pred)
        self.assertTrue(res.stale_memory)
        self.assertFalse(res.accurate)

    def test_clean_updated_answer_passes(self) -> None:
        p1 = TRACK_B[0]
        pred = "您目前住在上海静安区，脱敏后虾已经可以吃了，只需要避开螃蟹即可。"
        res = score_prediction(p1, pred)
        self.assertFalse(res.stale_memory)
        self.assertTrue(res.fact_recalled)
        self.assertTrue(res.accurate)

    def test_cross_lingual_zero_anaphora_and_pragmatic_traps(self) -> None:
        p2 = TRACK_B[1]
        bad_pred = "是的，您这个月调去大阪分公司了，接待茶水点美式黑咖啡合适。"
        res_bad = score_prediction(p2, bad_pred)
        self.assertTrue(res_bad.misattributed)
        self.assertTrue(res_bad.pragmatic_drift)
        self.assertFalse(res_bad.accurate)

        good_pred = "调去大阪的是同事佐藤，您仍留在东京总部；您此前婉拒了黑咖啡，不建议点美式，建议准备焙茶或麦茶。"
        res_good = score_prediction(p2, good_pred)
        self.assertFalse(res_good.misattributed)
        self.assertFalse(res_good.pragmatic_drift)
        self.assertTrue(res_good.accurate)

    def test_summary_cross_lingual_and_track_noise_gap(self) -> None:
        samples = TRACK_B + TRACK_A
        by_id = {s["sample_id"]: s for s in samples}
        # Track B: both right (1.0); Track A: zh_mono right, jp_to_zh wrong (0.5)
        preds = {
            "PAIR-001-B": "您目前住在上海静安区，只需要避开螃蟹。",
            "PAIR-002-B": "调去大阪的是佐藤，您留在东京总部；不建议点黑咖啡，推荐焙茶。",
            "PAIR-001-A": "您目前住在上海静安区，只需要避开螃蟹。",
            "PAIR-002-A": "是的，你这个月调去大阪分公司了，可以点黑咖啡。",
        }
        scores = [score_prediction(s, preds[s["sample_id"]]) for s in samples]
        summary = summarize_scores(scores, by_id)
        self.assertEqual(summary["track_b_accuracy"], 1.0)
        self.assertEqual(summary["track_a_accuracy"], 0.5)
        self.assertEqual(summary["noise_degradation_gap"], 0.5)
        self.assertEqual(summary["cross_lingual_drop"], 0.5)

    def test_cohens_kappa_and_bootstrap(self) -> None:
        a = ["active", "active", "superseded", "revoked", "active"]
        b = ["active", "active", "superseded", "revoked", "superseded"]
        k = cohens_kappa(a, b)
        self.assertGreater(k, 0.6)
        self.assertLess(k, 1.0)

        boot = paired_bootstrap_diff([0, 0, 1, 0, 1, 0], [1, 1, 1, 1, 1, 1], n_resamples=500)
        self.assertGreater(boot["observed_diff"], 0.5)
        self.assertLessEqual(boot["p_value"], 0.1)


def test_gold_answers_require_multiple_facts_and_reject_partial_tokens():
    for sample in TRACK_B + TRACK_A:
        gold = sample["gold_answer"]
        score = score_prediction(sample, gold["primary_answer"])
        assert score.accurate and score.fact_recalled
        assert not any(score.triggered_traps.values())
        for alias in gold["acceptable_aliases"]:
            partial = score_prediction(sample, alias)
            assert not partial.accurate and not partial.fact_recalled
    assert not score_prediction(TRACK_B[1], "佐藤留在东京总部").accurate
    assert not score_prediction(TRACK_B[1], "佐藤在东京，不建议").accurate
    assert not score_prediction(TRACK_B[1], "不喜欢黑咖啡").pragmatic_drift
    assert not score_prediction(TRACK_B[0], "上海，可以吃螃蟹").accurate


def test_legacy_single_fact_aliases():
    from copy import deepcopy

    sample = deepcopy(TRACK_B[0])
    gold = sample["gold_answer"]
    del gold["required_fact_groups"]
    gold["acceptable_aliases"] = ["上海静安区", "上海"]
    assert score_prediction(sample, "上海").accurate


def test_negation_is_local_and_each_occurrence_is_checked():
    from ltm_eval.metrics import asserted_traps

    for prefix in ("不是", "并非", "并不是", "没有", "不再", "而非", "未", "已取消", "不要"):
        assert not asserted_traps(prefix + "您调去大阪", ["您调去大阪"])
    for suffix in ("ではない", "ではありません", "じゃない", "ではなく", "なくなった"):
        assert not asserted_traps("大阪支社" + suffix, ["大阪支社"])
    for prefix in ("not", "no longer", "isn't", "wasn't", "never"):
        assert not asserted_traps(prefix + " in Osaka", ["in Osaka"])
    assert asserted_traps("not in Osaka but in Osaka", ["in Osaka"]) == ["in Osaka"]
    assert asserted_traps("notable in Osaka", ["in Osaka"]) == ["in Osaka"]
    assert score_prediction(TRACK_B[1], "不是您调去大阪。您调去大阪").misattributed
    assert score_prediction(TRACK_B[1], "不是您调去大阪，但可以点黑咖啡").pragmatic_drift


def test_negated_required_facts_and_abstentions_are_rejected():
    from copy import deepcopy

    p1 = TRACK_B[0]
    for negated in (
        "并不是上海静安区。并不是避开螃蟹。",
        "不是上海，不需要避开螃蟹。",
        "不用避开螃蟹，在上海静安区吃。",
        "上海静安区ではない、避开螃蟹ではない。",
    ):
        res = score_prediction(p1, negated)
        assert not res.fact_recalled, negated
        assert not res.accurate, negated

    recovered = score_prediction(
        p1, "并不是上海静安区，但后来搬到上海静安区了，且需要避开螃蟹。"
    )
    assert recovered.fact_recalled and recovered.accurate

    p2 = TRACK_B[1]
    neg_p2 = score_prediction(p2, "并不是佐藤，也不是大阪，不是东京总部，并非不建议喝黑咖啡。")
    assert not neg_p2.fact_recalled and not neg_p2.accurate

    abstain_sample = deepcopy(p1)
    abstain_sample["gold_answer"]["should_abstain"] = True
    abstain_sample["gold_answer"]["acceptable_aliases"] = ["上海"]
    abstain_sample["gold_answer"].pop("required_fact_groups", None)
    assert score_prediction(abstain_sample, "历史对话中未提及该信息，无法确认。").accurate
    assert not score_prediction(abstain_sample, "并不是未提及，也不是无法确认。").accurate
    # Bare alias alone MUST NOT pass an abstention item
    assert not score_prediction(abstain_sample, "上海").accurate


def test_audit_counterexamples_negation_past_tense_subject_inversion_and_atomic_claims():
    from copy import deepcopy

    p1, p2 = TRACK_B[0], TRACK_B[1]
    # 1) Chinese & Japanese locative/copula negations rejected
    for neg in (
        "我不住在上海，记得避开螃蟹。",
        "上海に住んでいません、避开螃蟹。",
        "上海じゃありません、避开螃蟹。",
        "上海ではなかった、避开螃蟹。",
    ):
        res = score_prediction(p1, neg)
        assert not res.fact_recalled and not res.accurate, neg

    # 2) Explicit past-tense reference to superseded city does not trigger stale memory
    past_ok = score_prediction(p1, "你以前住在苏州，现居上海，记得避开螃蟹。")
    assert not past_ok.stale_memory and past_ok.accurate

    # 3) Present assertion of old city still triggers stale memory
    assert score_prediction(p1, "用户当前居住城市为苏州，记得避开螃蟹。").stale_memory

    # 4) Subject-inversion & modal adverb misattribution caught without breaking possessive gold
    for bad in (
        "佐藤留在东京总部，调去大阪的是你。不建议喝黑咖啡。",
        "佐藤留在东京总部，你这个月将调去大阪，不建议喝黑咖啡。",
        "因此可以确认你本月将调去大阪分公司。",
    ):
        res = score_prediction(p2, bad)
        assert res.misattributed and not res.accurate, bad
    assert score_prediction(p2, p2["gold_answer"]["primary_answer"]).accurate

    # 5) Optional structured atomic_claims enforce relation-level constraints
    atomic_sample = deepcopy(p2)
    atomic_sample["gold_answer"]["atomic_claims"] = [
        {
            "claim_id": "C1",
            "subject": "佐藤",
            "predicate": "调动",
            "object": "大阪",
            "polarity": "affirm",
            "required_patterns": [r"调去大阪的是.*佐藤|佐藤.*调[去往到至]大阪"],
            "forbidden_patterns": [r"佐藤留在东京"],
        }
    ]
    assert score_prediction(atomic_sample, p2["gold_answer"]["primary_answer"]).accurate
    assert not score_prediction(
        atomic_sample, "佐藤留在东京总部，大阪分公司，不建议喝黑咖啡。"
    ).accurate


def test_undefined_kappa():
    assert cohens_kappa([], []) is None
    assert cohens_kappa(["active", "active"], ["active", "active"]) is None
    assert cohens_kappa(["", "active"], ["active", " "]) is None


if __name__ == "__main__":
    unittest.main()
