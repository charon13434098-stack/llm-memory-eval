"""All writes use temporary copies of the human-authored exemplars."""

import json
import shutil
import sys
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import pytest

from ltm_eval import cli
from ltm_eval import workbench as wb
from ltm_eval.schema_validator import load_jsonl


class WorkbenchTests(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def setup_files(self, tmp_path):
        self.folder = tmp_path
        self.a, self.b, self.csv = [
            Path(shutil.copy(path, self.folder))
            for path in (
                wb.ROOT / "data/exemplars/track_a_exemplars.jsonl",
                wb.ROOT / "data/exemplars/track_b_exemplars.jsonl",
                wb.ROOT / wb.IAA,
            )
        ]
        self.app = wb.Workbench(self.b, self.a, self.csv)
        self.state = self.get("state")

    def get(self, route):
        status, data = self.app.api("GET", "/api/" + route)
        self.assertEqual(status, 200, data)
        return data

    def post(self, route, data, expected=200):
        status, result = self.app.api("POST", "/api/" + route, data)
        self.assertEqual(status, expected, result)
        return result

    def edit(self, *samples):
        return {
            "revision": self.state["revision"],
            "samples": [{"original_id": s["sample_id"], "sample": s} for s in samples],
        }

    def test_quota_and_no_yaml(self):
        with patch.dict(sys.modules, yaml=None):
            matrix = wb.read_quota(wb.ROOT / wb.QUOTA)
        q = self.state["quota"]
        self.assertEqual(matrix, self.app.matrix)
        self.assertEqual(
            (q["pairs"], q["items"], q["total_pairs"], q["total_items"]), (2, 4, 48, 96)
        )
        self.assertEqual(len(q["cells"]), 16)
        self.assertEqual([c["target"] for c in q["cells"] if c["track_a"]], [3, 5])
        self.assertTrue(self.state["validation"]["ok"])
        custom = self.folder / "quota.yaml"
        custom.write_text(
            "quota_matrix:\n  temporal_conflict:\n    by_language:\n      zh_mono: 7\n"
        )
        self.assertEqual(wb.quota_progress(self.state, wb.read_quota(custom))["total_items"], 14)

    def test_dynamic_rules(self):
        rules = self.get("rules")
        self.assertEqual([r[0] for r in rules], [f"EC-{n:02}" for n in range(1, 13)])
        self.app.rules = self.folder / "rules.md"
        self.app.rules.write_text("| **EC-01** | a | b | c |\n")
        self.assertEqual(self.get("rules"), [["EC-01", "a", "b", "c"]])

    def test_live_validation_and_no_invalid_write(self):
        old = self.b.read_bytes()
        s = self.state["track_b"][0]
        s["query"]["text"] += "?"
        data = self.edit(s)
        self.assertIn("query must", self.post("validate", data)["errors"][0])
        self.post("save", data, 422)
        s["provenance"]["llm_generated_dialogue"] = True
        self.assertIn("ZERO-DISTILLATION", self.post("save", data, 422)["errors"][0])
        s["sessions"] = [None, {}]
        self.assertFalse(self.post("validate", data)["ok"])
        self.assertEqual(self.b.read_bytes(), old)

    def test_track_a_requires_matching_turn_provenance(self):
        a = self.state["track_a"][0]
        a["sessions"][0]["turns"][0]["source_tag"] = "upstream_realpersonachat"
        result = self.post("save", self.edit(a), 422)
        self.assertIn("source tags", result["errors"][0])

    def test_replace_and_stale_revision(self):
        s = self.state["track_a"][0]
        s["provenance"]["review_status"] = "adjudicated"
        data = self.edit(s)
        self.post("save", data)
        self.assertEqual(load_jsonl(self.a), self.state["track_a"])
        self.post("save", data, 409)
        self.assertEqual(len(list(self.folder.iterdir())), 3)

    def test_rollback_second_replace(self):
        old = (self.a.read_bytes(), self.b.read_bytes())
        a, b = self.state["track_a"][0], self.state["track_b"][0]
        for s in (a, b):
            s["provenance"]["review_status"] = "draft"
        replace = wb.os.replace

        def interrupted(tmp, dest):
            if dest == self.b:
                raise OSError("failed replace")
            replace(tmp, dest)

        with patch.object(wb.os, "replace", side_effect=interrupted):
            self.post("save", self.edit(a, b), 500)
        self.assertEqual((self.a.read_bytes(), self.b.read_bytes()), old)
        self.assertEqual(len(list(self.folder.iterdir())), 3)

    def test_create_pending_and_complete(self):
        a, b = self.state["track_a"][0], self.state["track_b"][0]
        self.a.write_text("")
        self.b.write_text("")
        for s in (b, a):
            data = {"revision": self.get("state")["revision"], "samples": [{"sample": s}]}
            if s is b:
                self.post("save", data, 422)
                data["allow_pending"] = True
            result = self.post("save", data)
            self.assertEqual(bool(result["warnings"]), s is b)
            self.assertEqual(self.get("state")["quota"]["pairs"], int(s is a))
            data["revision"] = self.get("state")["revision"]
            self.post("save", data, 409)

    def test_graft_preview_rekeys_colliding_ids(self):
        a, b = self.state["track_a"][0], self.state["track_b"][0]
        snippet = a["sessions"][0]
        body = {
            "sample_id": b["sample_id"],
            "source": a["provenance"]["upstream_sources"][0],
            "minutes": 10,
            "annotator_id": "A1",
            "snippets": [dict(**snippet, position="before")],
        }
        previous = self.a.read_bytes()
        preview = self.post("graft", body)
        self.assertTrue(preview["validation"]["ok"], preview)
        self.assertEqual(
            preview["sample"]["gold_answer"]["required_evidence_turns"], ["S3-T1", "S3-T3"]
        )
        self.assertEqual(preview["sample"]["provenance"]["review_status"], "draft")
        self.assertEqual(self.a.read_bytes(), previous)
        body["source"]["license"] = "invalid"
        self.post("graft", body, 400)

    def test_iaa_preview_persistence_and_missing_labels(self):
        iaa = self.get("iaa")
        old = self.csv.read_bytes()
        self.assertEqual(iaa["entity_kappa"], 1)
        first, second = iaa["rows"]
        first["annotator_2_entity"] = second["annotator_1_entity"]
        first["annotator_2_abstain"] = ""
        second["annotator_2_abstain"] = ""
        summary = self.post("iaa/preview", iaa)
        self.assertEqual(summary["entity_kappa"], 0)
        self.assertEqual(summary["disagreements"], {first["sample_id"]: ["entity"]})
        self.assertIsNone(summary["abstain_kappa"])
        self.assertEqual(self.csv.read_bytes(), old)
        self.post("iaa", iaa)
        self.assertEqual(self.get("iaa")["rows"], iaa["rows"])
        self.post("iaa", iaa, 409)

    def test_blind_redaction_and_save(self):
        task = self.get("blind")
        for field in ("gold_", "annotator_", "adjudication_notes", "is_probe", "source_tag"):
            self.assertNotIn(field, json.dumps(task))
        first = self.get("iaa")["rows"][0]
        row = dict(first, annotator_1_entity="ignored", annotator_2_status="active")
        payload = {"rows": [row], "revision": task["revision"]}
        self.assertTrue(task["tasks"][0]["completed"])
        self.post("blind", payload, 409)
        row["reopen"] = True
        self.assertEqual(self.post("blind", payload), {"saved": True})
        first["annotator_2_status"] = "active"
        self.assertEqual(self.get("iaa")["rows"][0], first)
        self.assertEqual(self.app.api("GET", "/unknown")[0], 404)

    def test_http_adapter_and_cli(self):
        with patch.object(wb, "serve", return_value=0) as serve:
            self.assertEqual(
                cli.main(["workbench", "--track-b", str(self.b), "--track-a", str(self.a)]), 0
            )
            self.assertEqual(serve.call_args.args[0].port, 8765)
        with wb.make_server(self.app, port=0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:

                def request(method, route, headers=None, body=None):
                    conn = HTTPConnection(*server.server_address, timeout=3)
                    try:
                        conn.request(method, route, body, headers or {})
                        r = conn.getresponse()
                        return r.status, r.read()
                    finally:
                        conn.close()

                self.assertIn(b"MEMORY LAB", request("GET", "/")[1])
                self.assertEqual(request("GET", "/blind")[0], 200)
                self.assertEqual(request("GET", "/api/state", {"Host": "bad.invalid"})[0], 403)
                self.assertEqual(request("POST", "/api/save", {"Origin": "null"})[0], 403)
                self.assertEqual(request("POST", "/api/save")[0], 415)
                headers = {"Content-Type": "application/json"}
                self.assertEqual(request("POST", "/api/validate", headers, "{")[0], 400)
                self.assertTrue(
                    json.loads(request("POST", "/api/validate", headers, "{}")[1])["ok"]
                )
            finally:
                server.shutdown()
                thread.join()

    def test_jsonl_unicode_separators_survive_save_and_restart(self):
        sample = self.state["track_b"][0]
        text = "a\u2028b\u2029c\u0085d"
        sample["gold_answer"]["rationale"] += text
        self.post("save", self.edit(sample))
        self.app = wb.Workbench(self.b, self.a, self.csv)
        assert self.get("state")["track_b"][0] == sample == load_jsonl(self.b)[0]

    def test_jsonl_rejected_before_either_replace(self):
        a, b = self.state["track_a"][0], self.state["track_b"][0]
        old = self.a.read_bytes(), self.b.read_bytes()
        for sample in (a, b):
            sample["gold_answer"]["rationale"] += "test"
        parse = wb.validator.parse_jsonl

        def broken(data, path):
            return (
                [] if path == self.b and b"test" in data and data != old[1] else parse(data, path)
            )

        with (
            patch.object(wb.validator, "parse_jsonl", side_effect=broken),
            patch.object(wb, "atomic_write") as write,
        ):
            self.post("save", self.edit(a, b), 400)
            write.assert_not_called()
        assert old == (self.a.read_bytes(), self.b.read_bytes())

    def test_failed_rollback_identifies_both_files(self):
        a, b = self.state["track_a"][0], self.state["track_b"][0]
        for sample in (a, b):
            sample["gold_answer"]["rationale"] += "test"
        original = wb.atomic_write
        old_a = self.a.read_bytes()

        def broken(path, data):
            if path == self.b:
                raise OSError("second write interrupted")
            if data == old_a:
                raise OSError("restore interrupted")
            original(path, data)

        with patch.object(wb, "atomic_write", side_effect=broken):
            msg = self.post("save", self.edit(a, b), 500)["error"]
        for token in (
            str(self.a),
            str(self.b),
            "rollback failed",
            "manual recovery",
            "second write interrupted",
            "restore interrupted",
        ):
            assert token in msg

    def test_csv_field_safety_and_reader_before_commit(self):
        old = self.csv.read_bytes()
        iaa = self.get("iaa")
        row = iaa["rows"][0]
        for value in [" " + prefix + "1" for prefix in "=+-@"] + ["x" * (wb.MAX_FIELD_LENGTH + 1)]:
            row["adjudication_notes"] = value
            self.post("iaa", iaa, 400)
            assert self.csv.read_bytes() == old
        row["adjudication_notes"] = 'note, "test"\r\nnext'
        with patch.object(wb.csv.DictWriter, "writerows", return_value=None):
            self.post("iaa", iaa, 400)
        assert self.csv.read_bytes() == old
        self.post("iaa", iaa)
        assert self.get("iaa")["rows"][0] == row

    def test_blind_only_redaction_progress_and_confirmation(self):
        tasks = self.get("blind")["tasks"]
        iaa = self.get("iaa")
        second = iaa["rows"][1]
        second["annotator_2_status"] = ""
        self.post("iaa", iaa)
        rows = load_jsonl(self.b)
        rows[0]["query"]["private"] = "unexpected secret"
        self.b.write_text("\n".join(map(json.dumps, rows)))
        self.app = wb.Workbench(self.b, self.a, self.csv, blind_only=True)
        for route in ("state", "iaa", "iaa/preview", "save", "validate", "rules", "graft"):
            for method in ("GET", "POST"):
                assert self.app.api(method, "/api/" + route)[0] == 404
        blind = self.get("blind")
        assert [task["completed"] for task in blind["tasks"]] == [True, False]
        assert blind["tasks"][0]["query"] == tasks[0]["query"]
        assert "unexpected secret" not in json.dumps(blind)
        second["annotator_2_status"] = "active"
        body = {"rows": [second], "revision": blind["revision"]}
        self.post("blind", body)
        updated = self.get("blind")
        assert all(t["completed"] for t in updated["tasks"])
        body["revision"] = updated["revision"]
        second["reopen"] = "true"
        self.post("blind", body, 409)
        second["reopen"] = True
        self.post("blind", body)
        args = cli.build_parser().parse_args(
            ["workbench", "--track-b", str(self.b), "--track-a", str(self.a), "--blind-only"]
        )
        assert args.blind_only


def test_cli_and_workbench_kappa_match_on_incomplete_pairs(tmp_path, capsys):
    csv_path = tmp_path / "iaa.csv"
    rows, fields = wb.read_iaa((wb.ROOT / wb.IAA).read_bytes())
    rows[0]["annotator_2_entity"] = " "
    rows[1]["annotator_1_status"] = ""
    rows[0]["annotator_2_abstain"] = rows[1]["annotator_2_abstain"] = ""
    with csv_path.open("w", newline="") as out:
        import csv

        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    assert cli.main(["kappa", "--csv", str(csv_path)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data == dict(rows=2, **wb.agreement(rows))
    assert data["eligible_pairs"] == {"entity": 1, "status": 1, "abstain": 0}
    assert data["observed_agreement"] == {"entity": 1, "status": 1, "abstain": None}
    assert all(data[key + "_kappa"] is None for key in wb.LABELS)


@pytest.mark.skipif(not shutil.which("node"), reason="Node is needed for the blind UI test")
def test_blind_ui_pending_banner_and_confirmation():
    """Exercise the shipped UI with a minimal DOM and no browser or network."""
    import subprocess

    html = Path(wb.__file__).with_suffix(".html").read_text(encoding="utf-8")
    script = html.split("<script>")[1].split("</script>")[0]
    annotate = script[script.index("async function annotate()") : script.index("function stats(")]
    harness = r"""
    const assert = require("node:assert/strict");
    const nodes = {}, main = {}, $ = key => nodes[key] ??= {};
    const names = [], historyView = () => "", esc = x => x;
    let accepted = false, submission;
    const confirm = () => accepted;
    const tasks = [true, false, true].map((completed, i) => ({sample_id: String(i), completed, query: {}}));
    const api = async (_, payload) => {
      if (!payload) return {tasks, revision: "current"};
      submission = payload.rows[0];
      tasks[submission.sample_id].completed = true;
    };
    const FormData = class { *[Symbol.iterator]() {} };
    (async () => {
      await annotate();
      assert.equal($("#task").selectedIndex, 1);
      await $("form").onsubmit({preventDefault() {}});
      assert.equal(submission.reopen, false);
      assert.match(main.innerHTML, /全部盲标任务已完成/);
      $("#task").selectedIndex = 2;
      $("#task").onchange({});
      $("#reopen").onclick();
      assert.doesNotMatch($("#taskView").innerHTML, /<form>/);
      accepted = true;
      $("#reopen").onclick();
      assert.match($("#taskView").innerHTML, /<form>/);
      await $("form").onsubmit({preventDefault() {}});
      assert.equal(submission.sample_id, "2");
      assert.equal(submission.reopen, true);
    })().catch(error => {console.error(error); process.exitCode = 1});
    """
    subprocess.run(["node", "-"], input=annotate + harness, text=True, check=True)
