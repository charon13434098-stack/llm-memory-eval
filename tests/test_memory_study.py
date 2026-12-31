"""The portfolio must audit from a clean checkout without downloading a model."""

import copy
import importlib.util
from pathlib import Path

import pytest

from ltm_eval.runner import predict_sample

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("memory_study", root / "scripts/memory_study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_archived_study_can_be_recomputed():
    data = study.read_page()
    assert study.verify(data)["pairs"]["hits"] == {"ZH": [19, 11, 2], "JA": [15, 15, 2]}
    assert len(data["runs"]) == 16
    assert not any("mock" in r["model"].lower() for r in data["runs"])
    assert all(r["qa_usage"]["completion_tokens"] > 0 for r in data["runs"])
    assert [
        p["responses"][0]["content"].strip()
        for p in data["pairs"]
        if p["responses"][0]["content"] == p["responses"][1]["content"]
    ] == ["B"] * 26


def test_reject_duplicate_or_missing_predictions():
    data = study.read_page()
    for rows in (data["runs"][:-1], data["runs"] + [data["runs"][0]]):
        with pytest.raises(ValueError):
            study.validate_pilot(rows)
    broken = copy.deepcopy(data["pairs"])
    broken[1]["responses"].pop()
    with pytest.raises(ValueError, match="intact pair"):
        study.check_attribution(broken)


def test_rescore_does_not_trust_baked_flags():
    data = study.read_page()
    score = data["runs"][0]["rule"]
    score["passed"] = not score["passed"]
    with pytest.raises(ValueError, match="Stale scoring"):
        study.verify(data)


def test_speaker_flip_preserves_all_text_and_question():
    row = {"quote": "quoted A", "turns": [("A", "quoted A"), ("B", "B")]}
    a, b = (study.question(row, state) for state in (False, True))
    assert "A：quoted A\nB：B" in a
    assert "B：quoted A\nA：B" in b
    assert a.split("\n\n")[-1] == b.split("\n\n")[-1]


def test_prompt_isolation():
    calls = []
    sample = study.cases()[0]
    sample["gold_answer"]["primary_answer"] = "NEVER_SEND_THIS"
    sample["query"]["text"] = "QA_STAGE_ONLY"

    def fake(**kwargs):
        calls.append(kwargs["user_prompt"])
        return {"content": "EXTRACTED" if len(calls) == 1 else "ANSWER", "usage": {}}

    cfg = {"mode": "two_stage", "extract_system_prompt": "extract", "qa_system_prompt": "answer"}
    result = predict_sample(sample, "S1", cfg, "test", fake)
    assert "QA_STAGE_ONLY" not in calls[0]
    assert "QA_STAGE_ONLY" in calls[1] and "EXTRACTED" in calls[1]
    assert sample["sessions"][0]["turns"][0]["text"] not in calls[1]
    assert "NEVER_SEND_THIS" not in "".join(calls)
    assert result["prediction"] == "ANSWER"


def test_html_record_is_inert(tmp_path):
    page = tmp_path / "study.html"
    data = {"prediction": "</script><script>throw 1</script> & <CA>"}
    html = study.embed(study.START + study.END, data)
    assert html.count("</script>") == 1
    page.write_text(html, encoding="utf-8")
    assert study.read_page(page) == data


def test_independent_validation_and_label_blind_gate():
    data = study.read_page()
    validation = data["holdout"]
    assert len(validation) == 64
    counts = study.review_gate(validation)
    assert counts == {"first_correct": 46, "accepted": 40, "kept_correct": 37, "deferred": 24}
    flipped = [dict(r, gold=study.flip(r["gold"])) for r in validation]
    assert study.review_gate(flipped)["accepted"] == counts["accepted"]
    assert counts["accepted"] + counts["deferred"] == 64
    data["holdout"][0] = data["pairs"][0]
    with pytest.raises(ValueError, match="Overlapping"):
        study.verify(data)


def test_invalid_label_is_not_accepted():
    assert (
        study.review_gate([{"responses": [{"content": "A"}, {"content": "unknown"}], "gold": "A"}])[
            "accepted"
        ]
        == 0
    )


def test_truncation_metadata_matches_generation_budget():
    data = study.read_page()
    row = next(r for r in data["runs"] if r["qa_usage"]["finish_reason"] == "length")
    row["qa_usage"]["completion_tokens"] -= 1
    with pytest.raises(ValueError, match="Invalid generation"):
        study.validate_pilot(data["runs"])


def test_attribution_diagnostics_reports_label_bias_wilson_and_baselines():
    data = study.read_page()
    summary = study.verify(data)
    holdout = summary["holdout"]["diagnostics"]
    assert holdout["first_accuracy"] == 0.7188
    assert holdout["first_wilson_95"] == [0.5987, 0.8141]
    assert holdout["kept_accuracy"] == 0.925
    assert holdout["kept_wilson_95"] == [0.8014, 0.9742]
    assert holdout["by_gold_label"]["A"]["first_correct"] == 14
    assert holdout["by_gold_label"]["A"]["kept_correct"] == 14
    assert holdout["by_gold_label"]["A"]["accepted"] == 17
    assert holdout["by_gold_label"]["A"]["deferred_bb"] == 15
    assert holdout["by_gold_label"]["B"]["first_correct"] == 32
    assert holdout["by_gold_label"]["B"]["kept_correct"] == 23
    assert holdout["by_gold_label"]["B"]["accepted"] == 23
    assert holdout["by_gold_label"]["B"]["deferred_bb"] == 9
    assert holdout["baselines"] == {
        "exact_quote_lookup_correct": None,
        "exact_quote_lookup_status": "unverified_without_source_archives",
        "turn_parity_correct": 64,
        "constant_b_correct": 32,
        "total": 64,
    }
    assert holdout["posthoc_b_only_candidate"] == {
        "exploratory_posthoc": True,
        "calls": 114,
        "full_swap_calls": 128,
        "call_reduction_pct": 10.94,
        "accepted": 40,
        "kept_correct": 37,
        "kept_errors": 3,
        "deferred": 24,
    }
    pairs = summary["pairs"]["diagnostics"]
    assert pairs["by_gold_label"]["A"]["first_correct"] == 13
    assert pairs["by_gold_label"]["B"]["first_correct"] == 31
    assert pairs["baselines"]["turn_parity_correct"] == 64

    # All-B edge case yields kept_accuracy=None and must not crash formatting
    all_b_rows = [
        {"gold": "A" if i % 2 == 0 else "B", "turn": i + 1, "responses": [{"content": "B"}, {"content": "B"}]}
        for i in range(4)
    ]
    edge = study.attribution_diagnostics(all_b_rows)
    assert edge["kept_accuracy"] is None and edge["kept_wilson_95"] is None
