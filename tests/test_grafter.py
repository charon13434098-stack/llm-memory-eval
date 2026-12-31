import unittest
from pathlib import Path

from ltm_eval.grafter import (
    detokenize_dulemon_zh,
    graft_track_a_from_track_b,
    sanitize_realpersonachat_ja,
)
from ltm_eval.schema_validator import load_jsonl, validate_matched_tracks

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK_B = load_jsonl(REPO_ROOT / "data" / "exemplars" / "track_b_exemplars.jsonl")


class TestGrafter(unittest.TestCase):
    def test_detokenize_dulemon_zh(self) -> None:
        raw = "p2: 是 的 ， 我 高中 毕业后 参军 了 。\tU7"
        self.assertEqual(detokenize_dulemon_zh(raw), "是的，我高中毕业后参军了。")

    def test_sanitize_realpersonachat_ja(self) -> None:
        self.assertEqual(
            sanitize_realpersonachat_ja("<AB>さんはいかがですか？"),
            "そちらはいかがですか？",
        )

    def test_deterministic_graft_passes_mirror_validation(self) -> None:
        tb_sample = TRACK_B[0]
        filler_before = [
            {
                "session_id": "F1",
                "timestamp": "2026-03-01",
                "language": "zh",
                "turns": [
                    {
                        "turn_id": "F1-T1",
                        "role": "assistant",
                        "text": "最近天气暖和不少了。",
                        "is_probe": False,
                        "source_tag": "upstream_dulemon",
                    },
                    {
                        "turn_id": "F1-T2",
                        "role": "user",
                        "text": "是啊，周末终于适合出门散步了。",
                        "is_probe": False,
                        "source_tag": "upstream_dulemon",
                    },
                ],
            }
        ]
        grafted = graft_track_a_from_track_b(
            tb_sample,
            filler_sessions_before=filler_before,
            filler_sessions_between=[],
            upstream_sources=[
                {
                    "dataset": "DuLeMon",
                    "license": "Apache-2.0-repo-zip-unconfirmed",
                    "dialogue_ids": ["self/test.json#sample"],
                    "sanitization_notes": "Unit test neutral weather snippet.",
                }
            ],
            author_time_minutes=10,
        )
        report = validate_matched_tracks([tb_sample], [grafted])
        self.assertTrue(report.ok, f"Errors: {report.errors}")
        # Evidence turns must have shifted from S1/S2 -> S2/S3
        self.assertEqual(grafted["gold_answer"]["required_evidence_turns"], ["S3-T1", "S3-T3"])


def test_bare_placeholders_and_honorifics():
    assert sanitize_realpersonachat_ja("<AA>、<AB>、<AA>さん") == "そちら、そちら、そちら"


if __name__ == "__main__":
    unittest.main()
