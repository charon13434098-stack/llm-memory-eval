import copy
import unittest
from pathlib import Path

from ltm_eval.schema_validator import (
    load_jsonl,
    validate_matched_tracks,
    validate_sample,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK_B_PATH = REPO_ROOT / "data" / "exemplars" / "track_b_exemplars.jsonl"
TRACK_A_PATH = REPO_ROOT / "data" / "exemplars" / "track_a_exemplars.jsonl"


class TestValidator(unittest.TestCase):
    def test_exemplars_pass_all_invariants(self) -> None:
        tb = load_jsonl(TRACK_B_PATH)
        ta = load_jsonl(TRACK_A_PATH)
        report = validate_matched_tracks(tb, ta)
        self.assertTrue(report.ok, f"Unexpected errors: {report.errors}")
        self.assertEqual(report.sample_count, 4)
        self.assertEqual(report.matched_pair_count, 2)
        self.assertEqual(report.warnings, [])

    def test_zero_distillation_guard_rejects_synthetic_data(self) -> None:
        sample = copy.deepcopy(load_jsonl(TRACK_B_PATH)[0])
        sample["provenance"]["distillation_free"] = False
        sample["provenance"]["llm_generated_dialogue"] = True
        errs = validate_sample(sample)
        self.assertTrue(any("ZERO-DISTILLATION VIOLATION" in e for e in errs))

    def test_unapproved_upstream_corpus_rejected(self) -> None:
        sample = copy.deepcopy(load_jsonl(TRACK_A_PATH)[1])
        sample["provenance"]["upstream_sources"][0]["dataset"] = "NTT-JMSC"
        errs = validate_sample(sample)
        self.assertTrue(any("unapproved upstream dataset" in e for e in errs))

    def test_mirror_query_mismatch_detected(self) -> None:
        tb = load_jsonl(TRACK_B_PATH)
        ta = copy.deepcopy(load_jsonl(TRACK_A_PATH))
        ta[0]["query"]["text"] = "被意外修改的不同问题"
        report = validate_matched_tracks(tb, ta)
        self.assertFalse(report.ok)
        self.assertTrue(any("query must be identical" in e for e in report.errors))


def test_self_score_invariant_for_traps_and_missing_groups():
    sample = load_jsonl(TRACK_B_PATH)[0]
    gold = sample["gold_answer"]
    gold["primary_answer"] = "上海"
    assert any("self-scoring" in msg for msg in validate_sample(sample))
    gold["primary_answer"] = "上海请避开螃蟹，不能吃虾"
    assert any("self-scoring" in msg for msg in validate_sample(sample))

    # Abstention items must also pass gold self-scoring (flipping should_abstain without abstention text fails)
    abstain_bad = copy.deepcopy(load_jsonl(TRACK_B_PATH)[0])
    abstain_bad["gold_answer"]["should_abstain"] = True
    assert any("self-scoring" in msg for msg in validate_sample(abstain_bad))


def test_track_a_allows_human_authored_original_haystack():
    sample = copy.deepcopy(load_jsonl(TRACK_A_PATH)[0])
    sample["provenance"]["construction_method"] = "human_authored_haystack"
    sample["provenance"]["upstream_sources"] = []
    for sess in sample["sessions"]:
        for turn in sess["turns"]:
            if turn["source_tag"].startswith("upstream_"):
                turn["source_tag"] = "human_original_haystack"
    assert validate_sample(sample) == []


def test_mirror_semantics_and_remapped_evidence():
    b, a = load_jsonl(TRACK_B_PATH), load_jsonl(TRACK_A_PATH)
    for path, value in (
        (("sessions", 1, "turns", 0, "text"), "changed"),
        (("sessions", 1, "turns", 0, "role"), "assistant"),
        (("sessions", 1, "timestamp"), "2026-03-09"),
        (("gold_memory_ledger", 0, "status"), "active"),
        (("gold_memory_ledger", 0, "entity"), "changed"),
        (("gold_memory_ledger", 0, "attribute"), "changed"),
        (("gold_memory_ledger", 0, "value"), "changed"),
        (("gold_memory_ledger", 0, "evidence_turns", 0), "S2-T3"),
        (("gold_answer", "required_evidence_turns", 0), "S1-T1"),
        (("gold_answer", "required_evidence_turns", 0), "S2-T1"),
        (("gold_answer", "required_fact_groups", 0), ["上海"]),
    ):
        changed = copy.deepcopy(a)
        obj = changed[0]
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] = value
        assert not validate_matched_tracks(b, changed).ok, path
    a[0]["gold_memory_ledger"].reverse()
    assert validate_matched_tracks(b, a).ok


def test_strict_rules_shared_by_validate_workbench_and_report(tmp_path, capsys):
    import json

    import pytest

    from ltm_eval import cli, report, workbench

    b = load_jsonl(TRACK_B_PATH)
    track = tmp_path / "a.jsonl"
    for path, value, error in (
        (("query", "answer"), "leak", "unknown field"),
        (("sessions", 0, "turns", 0, "source_tag"), "upstream_realpersonachat", "source tags"),
        (("provenance", "upstream_sources", 0, "dialogue_ids", 0), " ", "dialogue ID"),
        (("gold_answer", "acceptable_aliases", 0), "！？", "normalized"),
        (("gold_answer", "required_fact_groups", 0, 0), "…", "normalized"),
        (("gold_answer", "forbidden_errors", "stale_memory_traps", 0), " ", "normalized"),
        (("gold_memory_ledger", 0, "canonical_aliases", 0), "", "normalized"),
        (("gold_memory_ledger", 0, "entity"), [], "expected string"),
    ):
        a = load_jsonl(TRACK_A_PATH)
        obj = a[0]
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value
        track.write_text("\n".join(map(json.dumps, a)))
        assert cli.main(["validate", "--track-b", str(TRACK_B_PATH), "--track-a", str(track)]) == 1
        assert error in capsys.readouterr().out
        assert error in workbench.validate({"track_b": b, "track_a": a})["errors"][0]
        with pytest.raises(ValueError, match=error):
            report.analyze(b, a, [])
    assert not validate_matched_tracks(load_jsonl(TRACK_A_PATH), b).ok


if __name__ == "__main__":
    unittest.main()
