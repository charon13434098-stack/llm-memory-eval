"""Local human annotation service. No model calls or generated dialogue."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tempfile
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import grafter
from . import schema_validator as validator
from .metrics import agreement_stats

ROOT = Path(__file__).resolve().parents[2]
QUOTA = Path("configs/dataset_quota.yaml")
IAA = Path("data/iaa/blind_reannotation_template.csv")
RULES = Path("docs/annotation_guideline_v1.md")
MAX_FIELD_LENGTH = 16384
LABELS = ("entity", "status", "abstain")
TRACKS = ("track_b", "track_a")


def resource(path):
    return path if path.exists() else validator.project_file(str(path))


def read_quota(path):
    """Support the project's mapping-only quota YAML without requiring PyYAML."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml
    except ImportError:
        data = {}
        stack = [(-1, data)]
        for line in text.splitlines():
            line = line.partition("#")[0].rstrip()
            if not line:
                continue
            match = re.fullmatch(r"( *)([\w-]+):\s*(.*)", line)
            if not match:
                raise ValueError("Install PyYAML for non-mapping quota syntax")
            spaces, key, value = match.groups()
            while len(spaces) <= stack[-1][0]:
                stack.pop()
            node = stack[-1][1]
            node[key] = int(value) if value.isdigit() else value or {}
            if not value:
                stack.append((len(spaces), node[key]))
    else:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid quota YAML: {exc}") from exc
    matrix = {d: spec["by_language"] for d, spec in data["quota_matrix"].items()}
    targets = [n for row in matrix.values() for n in row.values()]
    if not targets or any(type(n) is not int or n < 0 for n in targets):
        raise ValueError("Quota targets must be non-negative integers")
    if data.get("total_pairs", sum(targets)) != sum(targets) or (
        data.get("total_items", sum(targets) * 2) != sum(targets) * 2
    ):
        raise ValueError("Quota totals disagree with matrix")
    return matrix


def quota_progress(tracks, matrix):
    cells = []
    for dimension, row in matrix.items():
        for language, target in row.items():
            ids = [
                {
                    s["pair_id"]
                    for s in tracks[t]
                    if isinstance(s.get("pair_id"), str)
                    and s.get("dimension") == dimension
                    and s.get("language_track") == language
                }
                for t in TRACKS
            ]
            cells.append(
                {
                    "dimension": dimension,
                    "language_track": language,
                    "target": target,
                    "track_b": len(ids[0]),
                    "track_a": len(ids[1]),
                    "pairs": len(ids[0] & ids[1]),
                }
            )
    total = sum(c["target"] for c in cells)
    return {
        "cells": cells,
        "total_pairs": total,
        "total_items": 2 * total,
        "pairs": sum(c["pairs"] for c in cells),
        "items": sum(c[t] for c in cells for t in TRACKS),
    }


def read_rules(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        [cell.strip().replace("**", "").replace("`", "") for cell in line.strip("|").split("|")]
        for line in lines
        if re.match(r"^\|\s*\*\*EC-\d+", line)
    ]


def agreement(rows, *, exclude_placeholders: bool = False):
    active_rows = (
        [
            r
            for r in rows
            if not str(r.get("adjudication_notes", "")).strip().startswith("Exemplar placeholder:")
        ]
        if exclude_placeholders
        else rows
    )
    results = {"disagreements": {}, "eligible_pairs": {}, "observed_agreement": {}}
    for name in LABELS:
        a, b = ([row[f"annotator_{i}_{name}"] or "" for row in active_rows] for i in (1, 2))
        stats = agreement_stats(a, b)
        results[name + "_kappa"] = stats["kappa"]
        for key in ("eligible_pairs", "observed_agreement"):
            results[key][name] = stats[key]
        for row, left, right in zip(active_rows, a, b):
            if left.strip() and right.strip() and left.strip() != right.strip():
                results["disagreements"].setdefault(row.get("sample_id", "?"), []).append(name)
    results["counts"] = results["eligible_pairs"]  # compatibility with earlier workbench clients
    return results


def atomic_write(path, content):
    """Replace one file in its own directory, preserving prior access mode."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            if path.exists():
                os.fchmod(out.fileno(), path.stat().st_mode & 0o777)
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def read_iaa(data):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    needed = {"sample_id", "adjudication_notes"} | {
        f"annotator_{i}_{k}" for i in (1, 2) for k in LABELS
    }
    rows = list(reader)
    if (
        not needed.issubset(fields)
        or len(fields) != len(set(fields))
        or any(None in row or None in row.values() or not row["sample_id"] for row in rows)
        or len({r["sample_id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Invalid IAA columns, row width or duplicate sample_id")
    return rows, fields


def check_cell(value):
    if len(value) > MAX_FIELD_LENGTH or value.lstrip().startswith(("=", "+", "-", "@")):
        raise ValueError("IAA field too long or starts with a spreadsheet formula prefix")


def completed(row):
    return all(row[f"annotator_2_{k}"].strip() for k in LABELS)


def validate(tracks, *, allow_missing_counterpart=False):
    result = validator.validate_matched_tracks(
        *(tracks[t] for t in TRACKS), allow_missing_counterpart=allow_missing_counterpart
    )
    return dict(**asdict(result), ok=result.ok)


def save_tracks(paths, tracks, changed, raw):
    # Stage and re-read the complete batch before replacing either side.
    staged = {}
    for t in sorted(changed):
        data = "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in tracks[t]
        ).encode()
        if validator.parse_jsonl(data, paths[t]) != tracks[t]:
            raise ValueError(f"JSONL round-trip failed for {paths[t]}")
        staged[t] = data
    previous = None
    for track, data in staged.items():
        try:
            atomic_write(paths[track], data)
        except Exception as exc:
            message = f"Write failed for {paths[track]} ({exc})"
            if previous is None:
                raise OSError(f"{message}. No tracks replaced.") from exc
            # The editor accepts at most two tracks, so only the first can need restoration.
            path = paths[previous]
            try:
                atomic_write(path, raw[previous])
            except Exception as rollback:
                raise OSError(
                    f"{message}. {path} rollback failed ({rollback}), manual recovery required"
                ) from rollback
            raise OSError(f"{message}. {path} restored.") from exc
        previous = track


def graft(sample, body):
    """Accept human snippets only. Namespace filler IDs to protect evidence remapping."""
    source = body["source"]
    dataset = source["dataset"]
    if (
        dataset not in validator.APPROVED_UPSTREAM
        or source["license"] != validator.APPROVED_UPSTREAM[dataset]
    ):
        raise ValueError("Unapproved source or license")
    zh = dataset == "DuLeMon"
    clean = grafter.detokenize_dulemon_zh if zh else grafter.sanitize_realpersonachat_ja
    groups = {"before": [], "between": []}
    for index, snippet in enumerate(body["snippets"]):
        turns = []
        for i, turn in enumerate(snippet["turns"]):
            turns.append(
                {
                    "turn_id": f"F{index}-T{i}",
                    "text": clean(turn["text"]),
                    "role": turn["role"],
                    "is_probe": False,
                    "source_tag": "upstream_" + dataset.lower(),
                }
            )
        groups[snippet["position"]].append(
            {"timestamp": snippet["timestamp"], "language": "zh" if zh else "ja", "turns": turns}
        )
    result = grafter.graft_track_a_from_track_b(
        sample, groups["before"], groups["between"], [source], body["minutes"]
    )
    result["provenance"].update(review_status="draft", annotator_id=body["annotator_id"])
    return result


class Conflict(ValueError):
    pass


class Workbench:
    def __init__(
        self, track_b, track_a, iaa_csv=IAA, quota=QUOTA, rules=RULES, *, blind_only=False
    ):
        self.blind_only = blind_only
        self.paths = {
            "track_b": Path(track_b).resolve(),
            "track_a": Path(track_a).resolve(),
            "iaa": Path(iaa_csv).resolve(),
        }
        if len({p.resolve() for p in self.paths.values()}) != 3:
            raise ValueError("Use distinct paths for both tracks and IAA")
        self.rules = resource(Path(rules))
        self.schema = validator.SCHEMA
        self.matrix = read_quota(resource(Path(quota)))
        self.lock = threading.Lock()

    def _read(self):
        raw = {k: p.read_bytes() for k, p in self.paths.items()}
        revision = hashlib.sha256(
            b"".join(hashlib.sha256(v).digest() for v in raw.values())
        ).hexdigest()
        tracks = {t: validator.parse_jsonl(raw[t], self.paths[t]) for t in TRACKS}
        rows, fields = read_iaa(raw["iaa"])
        return tracks, rows, fields, revision, raw

    def api(self, method, path, body=None):
        with self.lock:
            try:
                return self._route(method, path, body or {})
            except Conflict as exc:
                return 409, {"error": str(exc)}
            except (
                KeyError,
                ValueError,
                TypeError,
                IndexError,
                AttributeError,
                OverflowError,
                csv.Error,
            ) as exc:
                return 400, {"error": f"Invalid input: {exc}"}
            except OSError as exc:
                return 500, {"error": str(exc)}

    def _route(self, method, path, body):
        if self.blind_only and path != "/api/blind":
            return 404, {"error": "Unknown route"}
        if method == "GET" and path == "/api/rules":
            return 200, read_rules(self.rules)
        tracks, rows, fields, revision, raw = self._read()
        samples = {
            s["sample_id"]: s
            for items in tracks.values()
            for s in items
            if isinstance(s.get("sample_id"), str)
        }
        if method == "GET" and path == "/api/state":
            return 200, dict(
                **tracks,
                revision=revision,
                schema=self.schema,
                validation=validate(tracks),
                quota=quota_progress(tracks, self.matrix),
                sources=validator.APPROVED_UPSTREAM,
            )
        if method == "GET" and path == "/api/blind":
            tasks = []
            for row in rows:
                sid = row["sample_id"]
                s = samples.get(sid, {})
                sessions = [
                    {
                        "timestamp": session["timestamp"],
                        "turns": [
                            {k: turn[k] for k in ("turn_id", "role", "text")}
                            for turn in session["turns"]
                        ],
                    }
                    for session in s.get("sessions", [])
                ]
                query = {k: s["query"][k] for k in ("timestamp", "language", "text")} if s else None
                blind_code = "BLIND-" + hashlib.sha256(sid.encode("utf-8")).hexdigest()[:6].upper()
                tasks.append(
                    {
                        "sample_id": sid,
                        "blind_code": blind_code,
                        "sessions": sessions,
                        "query": query,
                        "completed": completed(row),
                    }
                )
            if body.get("shuffle"):
                tasks.sort(key=lambda item: item["blind_code"])
            return 200, {
                "tasks": tasks,
                "revision": revision,
                "status_options": ["active", "superseded", "revoked", "hypothetical_non_fact"],
                "entity_options": ["用户本人", "助手", "第三者（请注明）"],
            }
        if method == "GET" and path == "/api/iaa":
            return 200, dict(rows=rows, revision=revision, **agreement(rows))
        if method != "POST" or path not in {
            "/api/graft",
            "/api/validate",
            "/api/save",
            "/api/iaa",
            "/api/iaa/preview",
            "/api/blind",
        }:
            return 404, {"error": "Unknown route"}
        if path == "/api/graft":
            sample = samples[body["sample_id"]]
            if sample["data_track"] != "track_b":
                raise ValueError("Select Track B")
            result = graft(sample, body)
            return 200, {
                "sample": result,
                "validation": validate({"track_b": [sample], "track_a": [result]}),
            }
        if path != "/api/validate" and body.get("revision") != revision:
            raise Conflict("Files changed. Reload before saving.")
        if path in ("/api/validate", "/api/save"):
            changes = body.get("samples", [])
            if (
                not isinstance(changes, list)
                or len(changes) > 2
                or (not changes and path == "/api/save")
            ):
                raise ValueError("Supply one sample or a mirrored pair")
            changed = set()
            for edit in changes:
                s = edit["sample"]
                track = s["data_track"]
                if track in changed:
                    raise ValueError("Duplicate track")
                changed.add(track)
                target = tracks[track]
                old = edit.get("original_id")
                if old is None:
                    if s["sample_id"] in samples:
                        raise Conflict("Sample already exists")
                    target.append(s)
                else:
                    if old != s["sample_id"] or old not in samples or samples[old] not in target:
                        raise ValueError("Cannot change identity")
                    target[target.index(samples[old])] = s
            report = validate(
                tracks,
                allow_missing_counterpart=len(changes) == 1 and body.get("allow_pending") is True,
            )
            if path == "/api/validate":
                return 200, report
            if not report["ok"]:
                return 422, report
            save_tracks(self.paths, tracks, changed, raw)
            return 200, report
        by_id = {row["sample_id"]: row for row in rows}
        patches = body["rows"]
        if not isinstance(patches, list) or len({r["sample_id"] for r in patches}) != len(patches):
            raise ValueError("Expected an array of distinct sample IDs")
        for patch in patches:
            row = by_id[patch["sample_id"]]
            if path == "/api/blind" and patch["sample_id"] not in samples:
                raise ValueError("Blind task has no matching sample")
            if path == "/api/blind" and completed(row) and patch.get("reopen") is not True:
                raise Conflict(
                    "Completed blind task. Confirm Reopen / Edit before replacing labels."
                )
            allowed = {f"annotator_2_{name}" for name in LABELS}
            if path != "/api/blind":
                allowed.update(f"annotator_1_{name}" for name in LABELS)
                allowed.add("adjudication_notes")
            for key in allowed & patch.keys():
                value = patch[key]
                if not isinstance(value, str) or (
                    key.endswith("_abstain") and value not in ("true", "false", "")
                ):
                    raise ValueError(f"Invalid label: {key}")
                check_cell(value)
                row[key] = value
            if path == "/api/blind" and not all(patch.get(k, "").strip() for k in allowed):
                raise ValueError("Complete all three labels")
        if path != "/api/iaa/preview":
            output = io.StringIO(newline="")
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            encoding = "utf-8-sig" if raw["iaa"].startswith(b"\xef\xbb\xbf") else "utf-8"
            data = output.getvalue().encode(encoding)
            for field in fields:
                check_cell(field)
            for row in rows:
                for value in row.values():
                    check_cell(value)
            if read_iaa(data) != (rows, fields):
                raise ValueError("IAA CSV round-trip failed")
            atomic_write(self.paths["iaa"], data)
        if path == "/api/blind":
            return 200, {"saved": True}
        return 200, agreement(rows)


def handler_for(app):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, data, mime="application/json"):
            if mime == "application/json":
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if host not in self.server.allowed_hosts or (origin and origin != "http://" + host):
                return self.respond(403, {"error": "Local requests only"})
            path = urlsplit(self.path).path
            if app.blind_only and self.command == "GET" and path == "/":
                self.send_response(302)
                self.send_header("Location", "/blind")
                self.end_headers()
                return
            if self.command == "GET" and path in ("/", "/blind"):
                return self.respond(
                    200, Path(__file__).with_name("workbench.html").read_bytes(), "text/html"
                )
            body = None
            if self.command == "POST":
                if self.headers.get_content_type() != "application/json":
                    return self.respond(415, {"error": "Expected application/json"})
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 8 * 1024 * 1024:
                        return self.respond(413, {"error": "Invalid request size"})
                    body = json.loads(self.rfile.read(size))
                    if not isinstance(body, dict):
                        return self.respond(400, {"error": "Invalid JSON object"})
                except ValueError:
                    return self.respond(400, {"error": "Invalid JSON object"})
            self.respond(*app.api(self.command, path, body))

        do_POST = do_GET

    return Handler


def make_server(app, host="127.0.0.1", port=8765):
    server = ThreadingHTTPServer((host, port), handler_for(app))
    server.allowed_hosts = {
        f"{name}:{server.server_port}"
        for name in (host, server.server_address[0], "localhost", "127.0.0.1")
    }
    return server


def serve(args):
    app = Workbench(
        args.track_b, args.track_a, args.iaa_csv, args.quota, blind_only=args.blind_only
    )
    app._read()
    with make_server(app, args.host, args.port) as server:
        print(f"Human annotation · http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
