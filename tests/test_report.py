"""MOCK_PIPELINE_VERIFICATION. No benchmark items are generated in this suite."""

import contextlib
import csv
import importlib.util
import io
import json
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import pytest

from ltm_eval import cli, report, report_views
from ltm_eval.schema_validator import load_jsonl

ROOT = Path(__file__).resolve().parents[1]
B, A = [load_jsonl(ROOT / report.EXEMPLARS / f"track_{t}_exemplars.jsonl") for t in ("b", "a")]


def mock(sample, prediction, strategy="S0", **kwargs):
    return dict(
        mode=report.MOCK,
        model="fixture",
        sample_id=sample["sample_id"],
        prediction=prediction,
        strategy=strategy,
        **kwargs,
    )


GOLD = B[0]["gold_answer"]["primary_answer"]


class ReportTests(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def setup_files(self, tmp_path):
        self.out = tmp_path

    def test_exact_binomial(self):
        self.assertEqual(report.mcnemar(0, 0), 1)
        self.assertEqual(report.mcnemar(6, 0), 0.03125)
        self.assertEqual(report.mcnemar(1, 5), 14 / 64)
        self.assertEqual(report.mcnemar(25, 25), 1)
        with self.assertRaises(ValueError):
            report.mcnemar(-1, 2)

    def test_matched_only_no_marginal_subtraction(self):
        rows = [mock(B[0], GOLD), mock(A[0], "住在苏州"), mock(B[1], "您调去大阪")]
        data = report.analyze(B, A, reversed(rows), demo=True)
        self.assertEqual(data, report.analyze(B, A, rows, demo=True))
        summary = data["runs"][0]
        self.assertEqual(summary["track_b_accuracy"], 0.5)
        self.assertEqual(summary["coverage"], 0.75)
        self.assertEqual(summary["noise_degradation_gap"], 1)
        self.assertEqual(data["overall"]["noise_degradation_gap"], 1)
        self.assertEqual(summary["matched_pairs"], 1)
        all_pairs = next(x for x in data["noise"] if x["dimension"] == x["language"] == "All")
        self.assertEqual(
            (all_pairs["right_only"], all_pairs["ci_low"], all_pairs["ci_high"]), (1, 1, 1)
        )
        for cell in data["noise"]:
            if cell["language"] == "ZH-JA":
                self.assertEqual(cell["n"], 0)
                self.assertIsNone(cell["delta"])
                self.assertIsNone(cell["p_exact"])

    def test_strategy_pairing_and_models(self):
        rows = [
            mock(B[0], "住在苏州", "S0_raw_context"),
            mock(B[0], GOLD, "S2_structured_ledger"),
            mock(A[0], GOLD, "S2"),
            dict(mock(B[0], GOLD), model="other"),
        ]
        data = report.analyze(B, A, rows, demo=True)
        self.assertEqual(len(data["runs"]), 3)
        ab, aa = data["ablations"]
        self.assertEqual((ab["n"], ab["delta"], ab["data_track"]), (1, 1, "track_b"))
        self.assertEqual(aa["n"], 0)
        self.assertIsNone(aa["delta"])

    def test_turn_ids_adjacent_to_cjk(self):
        row = mock(B[0], "依据S2-T1及S2-T3作答", "S3")
        legacy = report.analyze(B, A, [dict(row, strategy="S0")], demo=True)
        self.assertEqual(legacy["items"][0]["cited_evidence"], ["S2-T1", "S2-T3"])
        self.assertEqual(report.evidence(B[0], row, "S3")["answer_citation_coverage"], 0)

    def test_grounding_and_error_flags(self):
        gold = B[0]["gold_answer"]
        rows = [
            mock(B[0], "不知道"),
            mock(A[0], "住在苏州"),
            mock(B[1], "您调去大阪，可以点黑咖啡"),
            mock(
                B[0],
                GOLD,
                "S2",
                extracted_memory=json.dumps(
                    [{"evidence_turn": k} for k in gold["required_evidence_turns"]]
                ),
            ),
            mock(B[0], GOLD, "S3"),
        ]
        data = report.analyze(B, A, rows, demo=True)
        modes = {r["failure_mode"]: r["count"] for r in data["attribution"] if r["count"]}
        for name in (
            "false_abstention",
            "stale_fact_recall",
            "pragmatic_drift",
            "cross_lingual_entity_mismatch",
            "missing_evidence_grounding",
        ):
            self.assertEqual(modes[name], 1)
        items = {r["strategy"]: r for r in data["items"]}
        self.assertEqual(items["S2"]["missing_evidence"], [])
        self.assertTrue(items["S3"]["accurate"])
        self.assertEqual(items["S3"]["failure_modes"], ["missing_evidence_grounding"])
        self.assertIsNone(items["S0"]["missing_evidence"])
        # Exercise a scoring branch absent from the exemplar set, in memory only.
        pred = mock(B[0], "住在苏州")
        abstain_gold = "记录中未提及相关信息，无法确认。"
        with (
            patch.dict(
                gold,
                should_abstain=True,
                primary_answer=abstain_gold,
                required_fact_groups=[["未提及", "无法确认"]],
            ),
            patch.dict(
                A[0]["gold_answer"],
                should_abstain=True,
                primary_answer=abstain_gold,
                required_fact_groups=[["未提及", "无法确认"]],
            ),
        ):
            result = report.analyze(B, A, [pred], demo=True)
            self.assertFalse(result["items"][0]["abstention_correct"])
            self.assertIn("missed_abstention", result["items"][0]["failure_modes"])
            self.assertEqual(result["overall"]["abstention_accuracy"], 0)

    def test_reject_ambiguous_runs_and_mock_leakage(self):
        row = mock(B[0], GOLD)
        for rows in (
            [],
            [row, row],
            [dict(row, sample_id="invalid")],
            [dict(row, data_track="track_a")],
            [dict(row, strategy="S9")],
            [dict(row, prediction=None)],
        ):
            with self.assertRaises(ValueError):
                report.analyze(B, A, rows, demo=True)
        with self.assertRaisesRegex(ValueError, "MOCK_PIPELINE_VERIFICATION"):
            report.analyze(B, A, [row])
        with self.assertRaises(ValueError):
            report.analyze(B, [], [row], demo=True)

    def test_directory_manifest_and_relative_path(self):
        row = mock(A[1], "佐藤")
        folder = self.out / "runs"
        folder.mkdir()
        path = folder / "MOCK_PIPELINE_VERIFICATION.jsonl"
        path.write_text(json.dumps(row) + "\n")
        self.assertEqual(list(report.prediction_rows([folder])), [row])
        manifest = self.out / "manifest.json"
        manifest.write_text(
            json.dumps(
                {"runs": [{"path": "runs/" + path.name, "model": "fixture", "strategy": "S0"}]}
            )
        )
        path.write_text(
            json.dumps({k: v for k, v in row.items() if k not in ("model", "strategy")})
        )
        self.assertEqual(list(report.prediction_rows([manifest])), [row])
        path.write_text(json.dumps(dict(row, model="different")))
        with self.assertRaises(ValueError):
            list(report.prediction_rows([manifest]))

    def test_demo_cli_roundtrip_and_markup(self):
        with (
            patch.object(report, "DEMO_DIR", self.out),
            patch.object(report, "EXEMPLARS", ROOT / report.EXEMPLARS),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli.main(["report", "--demo-mock"]), 0)
        data = json.loads((self.out / "evaluation_summary.json").read_text())
        self.assertEqual(data["mode"], report.MOCK)
        self.assertEqual((len(data["runs"]), len(data["items"])), (8, 32))
        for item in data["items"]:
            if item["strategy"] == "S3":
                self.assertTrue(item["prediction"].startswith(item["primary_answer"]))
                self.assertTrue(item["accurate"])
                self.assertEqual(item["answer_citation_coverage"], 1)
                self.assertEqual(item["ledger_evidence_coverage"], 1)
        html = (self.out / "evaluation_report.html").read_text()
        for label in ("@media print", "filter()", 'id="failures"', report.MOCK):
            self.assertIn(label, html)
        svgs = re.findall(r"<svg.*?</svg>", html, re.DOTALL)
        self.assertEqual(len(svgs), 5)
        for svg in svgs:
            ET.fromstring(svg)
        self.assertIn(report.MOCK, (self.out / "evaluation_report.md").read_text())

    def test_cli_real_options_and_demo_isolation(self):
        ns = cli.build_parser().parse_args(
            [
                "report",
                "--track-b",
                "b",
                "--track-a",
                "a",
                "--predictions",
                "p1",
                "p2",
                "--predictions",
                "p3",
                "--out-dir",
                "r",
            ]
        )
        self.assertEqual(ns.predictions, ["p1", "p2", "p3"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["report", "--demo-mock", "--out-dir", str(self.out)])
        self.assertEqual(list(self.out.iterdir()), [])

    def test_csv_fallback_literal_strings_and_html_escaping(self):
        row = mock(A[1], "=1+1<script>alert(1)</script>")
        data = report.analyze(B, A, [row], demo=True)
        with patch.dict(sys.modules, openpyxl=None):
            folder = report_views.publish(data, self.out)[0]
        self.assertEqual(len(list(folder.glob("*.csv"))), 8)
        for path in folder.glob("*.csv"):
            with path.open(encoding="utf-8-sig") as fh:
                record = next(csv.DictReader(fh))
                self.assertEqual(record["mode"], report.MOCK)
                if path.stem == "Item-Level Details":
                    self.assertTrue(record["prediction"].startswith("'="))
        self.assertNotIn("<script>alert", (self.out / "evaluation_report.html").read_text())

    @unittest.skipUnless(importlib.util.find_spec("openpyxl"), "optional export dependency")
    def test_workbook_round_trip(self):
        import openpyxl

        data = report.analyze(B, A, [mock(A[1], "=1+1")], demo=True)
        path = report_views.spreadsheet(data, self.out)
        workbook = openpyxl.load_workbook(path)
        self.addCleanup(workbook.close)
        self.assertEqual(len(workbook.worksheets), 8)
        for sheet in workbook:
            self.assertEqual(sheet.freeze_panes, "B3")
            self.assertIn(report.MOCK, sheet["A1"].value)
        ws = workbook["Prompt Ablation S0-S3"]
        col = [c.value for c in ws[2]].index("accuracy") + 1
        self.assertIn("%", ws.cell(3, col).number_format)
        ws = workbook["Item-Level Details"]
        col = [c.value for c in ws[2]].index("prediction") + 1
        self.assertEqual(ws.cell(3, col).data_type, "s")


@pytest.mark.parametrize(
    "short,full",
    [
        ("S0", "S0_raw_context"),
        ("S1", "S1_naive_summary"),
        ("S2", "S2_structured_ledger"),
        ("S3", "S3_conflict_crosslingual_gated"),
    ],
)
def test_strategy_normalization_precedes_manifest_check(tmp_path, short, full):
    manifest, path = tmp_path / "runs.json", tmp_path / "run.jsonl"
    for spec, actual in ((short, full), (full, short)):
        manifest.write_text(json.dumps([{"path": path.name, "strategy": spec}]))
        path.write_text(json.dumps(mock(B[0], GOLD, actual)))
        assert next(report.prediction_rows([manifest]))["strategy"] == short
    path.write_text(json.dumps(mock(B[0], GOLD, short + "_bogus")))
    with pytest.raises(ValueError, match="Unknown strategy"):
        list(report.prediction_rows([manifest]))
    with pytest.raises(ValueError, match="Unknown strategy"):
        report.analyze(B, A, report.prediction_rows([path]), demo=True)


def test_score_and_report_share_matched_noise(tmp_path, capsys):
    rows = [
        mock(B[0], GOLD),
        mock(A[0], "住在苏州", "S0_raw_context"),
        mock(B[1], "佐藤"),
        dict(mock(A[1], "佐藤"), model="other"),
    ]
    path = tmp_path / "pred.jsonl"
    path.write_text("\n".join(map(json.dumps, rows + [dict(rows[0], sample_id="unknown")])))
    assert (
        cli.main(
            [
                "score",
                "--track-b",
                str(ROOT / report.EXEMPLARS / "track_b_exemplars.jsonl"),
                "--track-a",
                str(ROOT / report.EXEMPLARS / "track_a_exemplars.jsonl"),
                "--predictions",
                str(path),
            ]
        )
        == 0
    )
    score = json.loads(capsys.readouterr().out)
    assert score["unknown_sample_ids"] == ["unknown"]
    assert score["unmatched_sample_ids"] == ["PAIR-002-A", "PAIR-002-B"]
    data = report.analyze(B, A, rows, demo=True)
    assert score["matched_pairs"] == score["noise_degradation_gap"] == 1
    for result, expected in [(score, data["overall"]), *zip(score["runs"], data["runs"])]:
        for key in ("matched_pairs", "noise_degradation_gap", "unmatched_sample_ids"):
            assert result[key] == expected[key]
    assert score["runs"][1]["noise_degradation_gap"] is None


@pytest.mark.parametrize(
    "suffix,coverage,invalid",
    [
        ("", 0, []),
        (" [S2-T1] [S2-T3] 下文", 0, []),
        (" [S2-T1] [S99-T1]", 0.5, ["S99-T1"]),
        (" [S2-T1, S2-T3]。", 1, []),
    ],
)
def test_s3_requires_answer_end_citations(suffix, coverage, invalid):
    ids = B[0]["gold_answer"]["required_evidence_turns"]
    row = mock(
        B[0],
        GOLD + suffix,
        "S3",
        evidence_turns=ids,
        extracted_memory=json.dumps([{"evidence_turns": ids}]),
    )
    data = report.analyze(B, A, [row], demo=True)
    for detail in (data["items"][0], data["runs"][0], data["overall"]):
        assert detail["ledger_evidence_coverage"] == 1
        assert detail["answer_citation_coverage"] == coverage
        assert detail["invalid_citation_ids"] == invalid
    item = data["items"][0]
    assert item["accurate"]
    assert bool(item["missing_evidence"]) == (coverage < 1)
    assert ("invalid_citation" in item["failure_modes"]) == bool(invalid)
    assert "<th>answer citation coverage</th>" in report_views.html(data)


def test_s3_correct_answer_citations_do_not_count_for_ledger():
    row = mock(
        B[0], GOLD + " [S2-T1] [S2-T3]", "S3", extracted_memory=[{"evidence_turn": "S99-T1"}]
    )
    item = report.analyze(B, A, [row], demo=True)["items"][0]
    assert item["answer_citation_coverage"] == 1
    assert item["ledger_evidence_coverage"] == 0
    assert item["invalid_citation_ids"] == ["S99-T1"]
    assert item["failure_modes"] == ["invalid_citation"]
