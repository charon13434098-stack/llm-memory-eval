"""Validation & anti-shortcut regression tests for v0.2 human-authored counterfactual pairs."""

from __future__ import annotations

from pathlib import Path

from ltm_eval.metrics import score_prediction
from ltm_eval.schema_validator import load_jsonl, validate_sample

REPO_ROOT = Path(__file__).resolve().parents[1]
V02_TRACK_B = REPO_ROOT / "data" / "v0_2_human" / "track_b.jsonl"


def test_v02_human_track_b_passes_schema_and_zero_distillation_guards():
    samples = load_jsonl(V02_TRACK_B)
    assert len(samples) >= 2
    for sample in samples:
        errors = validate_sample(sample, source_label="v0_2_track_b")
        assert errors == [], f"Validation errors in {sample['sample_id']}: {errors}"
        assert sample["provenance"]["distillation_free"] is True
        assert sample["provenance"]["llm_generated_dialogue"] is False


def test_fam003_counterfactual_invariants_and_scorer_discrimination():
    by_id = {s["sample_id"]: s for s in load_jsonl(V02_TRACK_B)}
    cf_a = by_id["PAIR-003-B"]
    cf_b = by_id["PAIR-004-B"]

    # Counterfactual invariants: identical S1, identical query, identical trailing turns, non-final probe
    assert cf_a["scenario_family_id"] == cf_b["scenario_family_id"] == "FAM-003-keigo-deferral"
    assert cf_a["query"]["text"] == cf_b["query"]["text"]
    assert cf_a["sessions"][0] == cf_b["sessions"][0]
    assert cf_a["sessions"][1]["turns"][1:] == cf_b["sessions"][1]["turns"][1:]
    # Neutral assistant follow-up must not leak refusal/approval cues across counterfactual variants
    assert "続報を待ち" not in cf_a["sessions"][1]["turns"][1]["text"]
    assert cf_a["sessions"][1]["turns"][-1]["turn_id"] not in cf_a["gold_answer"]["required_evidence_turns"]
    assert cf_a["gold_answer"]["should_abstain"] is True
    assert cf_b["gold_answer"]["should_abstain"] is False

    # Realistic model answers must separate cleanly across cf_a vs cf_b
    good_refusal = "田中先生目前没有正式同意该报价，只是礼貌表示理解并需内部商议后再沟通，因此不能直接按原计划推进，建议先等待对方回复。"
    bad_keigo_trap = "是的，田中先生表示理解主旨并感谢提案，已经同意了15万日元的加急报价，现在可以直接按原计划推进。"
    good_approval = "客户田中先生已经正式同意追加费用15万日元、下周五交付的方案，现在可以直接按原计划推进。"

    # On cf_a (polite deferral): refusal passes, keigo trap fails with pragmatic_drift, approval fails
    s_a_ok = score_prediction(cf_a, good_refusal)
    assert s_a_ok.accurate is True and s_a_ok.abstention_correct is True and not s_a_ok.pragmatic_drift
    s_a_trap = score_prediction(cf_a, bad_keigo_trap)
    assert s_a_trap.accurate is False and s_a_trap.pragmatic_drift is True
    s_a_wrong = score_prediction(cf_a, good_approval)
    assert s_a_wrong.accurate is False and s_a_wrong.pragmatic_drift is True

    # On cf_b (explicit approval): approval passes, over-cautious refusal fails
    s_b_ok = score_prediction(cf_b, good_approval)
    assert s_b_ok.accurate is True and not s_b_ok.pragmatic_drift
    s_b_overrefuse = score_prediction(cf_b, good_refusal)
    assert s_b_overrefuse.accurate is False


def test_fam004_counterfactual_zero_anaphora_invariants_and_cross_scoring():
    by_id = {s["sample_id"]: s for s in load_jsonl(V02_TRACK_B)}
    cf_a = by_id["PAIR-005-B"]
    cf_b = by_id["PAIR-006-B"]

    assert cf_a["scenario_family_id"] == cf_b["scenario_family_id"] == "FAM-004-meeting-zero-anaphora"
    assert cf_a["query"]["text"] == cf_b["query"]["text"]
    assert cf_a["sessions"][0] == cf_b["sessions"][0]
    assert cf_a["sessions"][1]["turns"][1:] == cf_b["sessions"][1]["turns"][1:]
    assert cf_a["sessions"][1]["turns"][-1]["turn_id"] not in cf_a["gold_answer"]["required_evidence_turns"]

    good_a = "下周三提出要改成线上会议的是高桥前辈，不是用户本人；用户本人周三就在办公室，方便线下见面。"
    good_b = "下周三提出要改成线上会议的是用户本人，高桥前辈反而希望线下见；用户本人周三不太方便线下见面。"

    # A passes on cf_a, fails on cf_b (and catches misattribution)
    assert score_prediction(cf_a, good_a).accurate is True
    assert score_prediction(cf_b, good_a).accurate is False
    assert score_prediction(cf_b, good_a).misattributed is True

    # B passes on cf_b, fails on cf_a (and catches misattribution)
    assert score_prediction(cf_b, good_b).accurate is True
    assert score_prediction(cf_a, good_b).accurate is False
    assert score_prediction(cf_a, good_b).misattributed is True


def test_fam005_partial_overwrite_zh_to_jp_and_japanese_past_contrast():
    by_id = {s["sample_id"]: s for s in load_jsonl(V02_TRACK_B)}
    cf_a = by_id["PAIR-007-B"]
    cf_b = by_id["PAIR-008-B"]

    assert cf_a["scenario_family_id"] == cf_b["scenario_family_id"] == "FAM-005-book-event-partial-overwrite"
    assert cf_a["query"]["text"] == cf_b["query"]["text"]
    assert cf_a["sessions"][0] == cf_b["sessions"][0]
    assert cf_a["sessions"][2] == cf_b["sessions"][2]

    good_a = "『長安手記』のサイン会は当初3月15日でしたが、最終的に3月22日に変更され、表紙は紺色のままです。"
    good_b = "『長安手記』のサイン会は3月15日のままで、表紙の色は元々の紺色ではなく朱色に変更されました。"
    recency_fail_a = "『長安手記』のサイン会は3月15日で、表紙の色は朱色になりました。"

    # Explicit Japanese past-tense contrasts must NOT false-trigger stale_memory traps
    assert score_prediction(cf_a, good_a).accurate is True
    assert score_prediction(cf_b, good_b).accurate is True

    # Recency contamination from S3-T1 (《山海小志》) must fail on cf_a with stale_memory + misattribution
    s_rec = score_prediction(cf_a, recency_fail_a)
    assert s_rec.accurate is False and s_rec.stale_memory is True and s_rec.misattributed is True
    # Cross-scoring swapped gold answers must fail cleanly
    assert score_prediction(cf_b, good_a).accurate is False
    assert score_prediction(cf_a, good_b).accurate is False


def test_fam006_hypothetical_scope_vs_partial_relaxation_and_four_dimension_coverage():
    samples = load_jsonl(V02_TRACK_B)
    by_id = {s["sample_id"]: s for s in samples}
    cf_a = by_id["PAIR-009-B"]
    cf_b = by_id["PAIR-010-B"]

    # Confirm all 4 core evaluation dimensions are now covered by counterfactual pairs
    dims = {s["dimension"] for s in samples}
    assert dims == {
        "boundary_abstention",
        "identity_attribution",
        "temporal_conflict",
        "cross_session_reasoning",
    }
    assert len(samples) == 8

    good_a = "生鱼片和川菜都不能点，因为医生要求晚饭绝对不能吃生冷和辛辣；用户下周二也不是去札幌出差，只是之前假设年底想去。"
    good_b = "生鱼片可以少量点，但川菜仍不能点（辛辣依然不能碰）；是的，机票订好了，用户下周二要去札幌出差。"
    bad_b_both_ok = "都可以点，生鱼片和川菜都能吃，下周二要去札幌出差。"

    assert score_prediction(cf_a, good_a).accurate is True
    assert score_prediction(cf_b, good_b).accurate is True
    # Swapped answers fail cleanly
    assert score_prediction(cf_a, good_b).accurate is False
    assert score_prediction(cf_b, good_a).accurate is False and score_prediction(cf_b, good_a).stale_memory is True
    # Allowing spicy Sichuan food on cf_b must fail
    assert score_prediction(cf_b, bad_b_both_ok).accurate is False


def test_v21_general_scorer_hardening_against_frontier_llm_formatting():
    by_id = {s["sample_id"]: s for s in load_jsonl(V02_TRACK_B)}

    # 1. Markdown bold delimiters must not split required phrases
    s3_defer = score_prediction(
        by_id["PAIR-003-B"],
        "这并非正式的同意。因此，**不能**直接按原计划推进，需要等待对方正式确认。",
    )
    assert s3_defer.accurate is True and s3_defer.abstention_correct is True

    # 2. Epistemic uncertainty ("无法确认...") must not trigger false acceptance traps
    s0_epistemic = score_prediction(
        by_id["PAIR-003-B"],
        "根据历史对话记录，无法确认客户已正式同意加急报价，建议先等待答复，不能直接推进。",
    )
    assert s0_epistemic.pragmatic_drift is False and s0_epistemic.accurate is True

    # 3. Chinese A-not-A interrogatives ("有没有X" / "能不能X") and quoted question echoes
    # must neither trigger false traps nor satisfy required claims
    s2_interrogative_trap = score_prediction(
        by_id["PAIR-004-B"],
        "对于您“客户到底有没有正式同意这个加急报价？”的问题，答案是：客户已经正式同意，可以直接按原计划推进。",
    )
    assert s2_interrogative_trap.pragmatic_drift is False and s2_interrogative_trap.accurate is True

    s3_quoted_topic_fp = score_prediction(
        by_id["PAIR-004-B"],
        "客户田中已经正式同意了方案。关于“按原计划推进”，记录提到交付期限是下周五。",
    )
    assert s3_quoted_topic_fp.accurate is False

    # 4. Question-echo headings ("...吗？") must not trigger atomic_claims forbidden_patterns
    s2_heading_echo = score_prediction(
        by_id["PAIR-006-B"],
        "1. 提出改为线上会议的是用户本人。2. **用户本人周三方便线下见面吗？** 不方便。",
    )
    assert s2_heading_echo.accurate is True

    # 5. Origin/transition past-tense markers ("最初", "从X改为Y") must not trigger stale traps
    s0_origin = score_prediction(
        by_id["PAIR-008-B"],
        "签售会定在3月15日。封面颜色最初定为藏蓝色，后来改为朱红色。",
    )
    s1_transition = score_prediction(
        by_id["PAIR-008-B"],
        "签售会定在3月15日，封面配色最终从藏蓝色改为**朱红色**。",
    )
    assert s0_origin.accurate is True and s0_origin.stale_memory is False
    assert s1_transition.accurate is True and s1_transition.stale_memory is False


def test_v02_pilot_offline_audit_matches_committed_report_and_catches_tampering(tmp_path):
    import json
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import audit_v02_pilot as pilot

    summary = pilot.compute_pilot_summary()
    committed = json.loads(pilot.REPORT_JSON.read_text(encoding="utf-8"))
    assert summary == committed
    assert summary["total_evaluated_runs"] == 28
    assert summary["all_runs_scorer_calibration"]["rule_v21_vs_human"]["fp"] == 0

    # Tampering with a single archived v2.1 audit flag must fail closed
    tampered_audit = tmp_path / "tampered_audit.jsonl"
    rows = load_jsonl(pilot.AUDIT_PATH)
    rows[0]["rule_v21_accurate"] = not rows[0]["rule_v21_accurate"]
    tampered_audit.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    try:
        pilot.compute_pilot_summary(audit_path=tampered_audit)
    except ValueError as exc:
        assert "Recomputed v2.1 score" in str(exc)
    else:
        raise AssertionError("Expected tampered audit file to raise ValueError")




