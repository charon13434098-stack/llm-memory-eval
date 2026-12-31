"""Strict pure-stdlib validator for zero-distillation matched-pair LTM datasets.

Checks:
1. Required fields, enums, and structural invariants matching schemas/memory_sample.schema.json.
2. Hard zero-distillation guards (`distillation_free is True`, `llm_generated_dialogue is False`).
3. Upstream license allow-list for Track A (`DuLeMon` Apache-2.0, `RealPersonaChat` CC-BY-SA-4.0).
4. Evidence turn referential integrity (`evidence_turns` & `required_evidence_turns` exist in `sessions`).
5. Matched-pair mirror invariants between Track A and Track B for identical `pair_id`.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .metrics import normalize_text, score_prediction


def project_file(relative: str) -> Path:
    source = Path(__file__).resolve().parents[2] / relative
    if source.exists():
        return source
    return Path(sys.prefix) / "share/llm-memory-eval" / relative


SCHEMA = json.loads(project_file("schemas/memory_sample.schema.json").read_text(encoding="utf-8"))
APPROVED_UPSTREAM = {
    "DuLeMon": "Apache-2.0-repo-zip-unconfirmed",
    "RealPersonaChat": "CC-BY-SA-4.0",
}


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sample_count: int = 0
    matched_pair_count: int = 0

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def shape_errors(value, spec, name):
    """Cover the structural subset used by memory_sample.schema.json before semantic checks."""
    if "const" in spec:
        if value is not spec["const"]:
            yield f"{name}: ZERO-DISTILLATION VIOLATION"
        return
    kind = spec["type"]
    if isinstance(kind, list):
        if value is None and "null" in kind:
            return
        kind = kind[0]
    types = {
        "array": (list,),
        "object": (dict,),
        "number": (int, float),
        "boolean": (bool,),
        "string": (str,),
    }
    if type(value) not in types[kind]:
        yield f"{name}: expected {kind}"
    elif kind == "object":
        for key in spec["required"]:
            if key not in value:
                yield f"{name}.{key}: required"
        for key, child in value.items():
            if key not in spec["properties"]:
                yield f"{name}.{key}: unknown field"
            else:
                yield from shape_errors(child, spec["properties"][key], f"{name}.{key}")
    elif kind == "array":
        if len(value) < spec.get("minItems", 0):
            yield f"{name}: too few items"
        for i, child in enumerate(value):
            yield from shape_errors(child, spec["items"], f"{name}[{i}]")
    elif kind == "string" and len(value.strip()) < spec.get("minLength", 0):
        yield f"{name}: too short"
    elif kind == "number" and (
        (isinstance(value, float) and not math.isfinite(value)) or value < spec.get("minimum", 0)
    ):
        yield f"{name}: invalid number"
    elif kind == "string" and "pattern" in spec and not re.fullmatch(spec["pattern"], value):
        yield f"{name}: invalid format"
    elif kind == "string" and "enum" in spec and value not in spec["enum"]:
        if name.endswith(".dataset"):
            yield f"{name}: unapproved upstream dataset '{value}'"
        else:
            yield f"{name}: expected one of {spec['enum']}"


def parse_jsonl(data: bytes, source) -> list[dict[str, Any]]:
    records = []
    for lineno, line in enumerate(data.decode("utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            # Preserve the line-oriented parse error contract for non-object JSON.
            raise ValueError(f"{source}:{lineno}: JSONL row must be an object")  # noqa: TRY004
        records.append(obj)
    return records


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return parse_jsonl(path.read_bytes(), path)


def validate_sample(sample: dict[str, Any], source_label: str = "") -> list[str]:
    """Shape validation must succeed before semantic checks access nested fields."""
    sid = sample.get("sample_id", "?") if isinstance(sample, dict) else "?"
    prefix = f"[{source_label}:{sid}]" if source_label else f"[{sid}]"
    errors = list(shape_errors(sample, SCHEMA, prefix))
    if errors:
        return errors

    def fail(message):
        errors.append(f"{prefix} {message}")

    track = sample["data_track"]
    is_a = track == "track_a"
    if sid != sample["pair_id"] + ("-A" if is_a else "-B"):
        fail("sample_id must match pair_id and data_track")
    prov = sample["provenance"]
    sources = prov["upstream_sources"]
    if is_a:
        allowed_methods = {"human_corpus_grafted", "human_authored_haystack"}
        if prov["construction_method"] not in allowed_methods:
            fail(f"{track} requires construction_method in {sorted(allowed_methods)}")
        if prov["construction_method"] == "human_corpus_grafted" and not sources:
            fail("Track A human_corpus_grafted must declare audited upstream_sources")
        if prov["construction_method"] == "human_authored_haystack" and sources:
            fail("Track A human_authored_haystack must have empty upstream_sources")
    else:
        if prov["construction_method"] != "human_authored_concise":
            fail(f"{track} requires construction_method=human_authored_concise")
        if sources:
            fail("Only Track A human_corpus_grafted may declare audited upstream_sources")
    declared = set()
    for src in sources:
        ds = src["dataset"]
        declared.add("upstream_" + ds.lower())
        if src["license"] != APPROVED_UPSTREAM[ds]:
            fail(f"license mismatch for {ds}")
        if any(not did.strip() for did in src["dialogue_ids"]):
            fail("empty upstream dialogue ID")

    actual, turn_ids, probes = set(), set(), set()
    prev_ts = ""
    for session in sample["sessions"]:
        if session["timestamp"] < prev_ts:
            fail("session timestamps must be non-decreasing")
        prev_ts = session["timestamp"]
        for turn in session["turns"]:
            tid = turn["turn_id"]
            if not tid.startswith(session["session_id"] + "-T"):
                fail(f"invalid turn_id {tid} for session")
            if tid in turn_ids:
                fail(f"duplicate turn_id {tid}")
            turn_ids.add(tid)
            tag = turn["source_tag"]
            if tag.startswith("upstream_"):
                actual.add(tag)
            if turn["is_probe"] != (tag == "human_probe"):
                fail(f"is_probe disagrees with source_tag at {tid}")
            if turn["is_probe"]:
                probes.add(tid)
    if actual != declared:
        fail("upstream source tags disagree with provenance")
    if not probes:
        fail("must contain at least one turn with is_probe=true")
    if sample["query"]["timestamp"] < prev_ts:
        fail("query.timestamp precedes final session")

    def check_terms(name, terms):
        if any(not normalize_text(term) for term in terms):
            fail(f"{name} contains an empty normalized phrase")

    def check_evidence(name, ids):
        for tid in ids:
            if tid not in turn_ids:
                fail(f"{name} references missing turn_id '{tid}'")
            elif tid not in probes:
                fail(f"{name} references non-probe evidence {tid}")

    seen = set()
    for rec in sample["gold_memory_ledger"]:
        mid = rec["memory_id"]
        if mid in seen:
            fail(f"duplicate memory_id {mid}")
        seen.add(mid)
        check_evidence(f"ledger item {mid}", rec["evidence_turns"])
        check_terms(f"{mid}.canonical_aliases", rec["canonical_aliases"])
    gold = sample["gold_answer"]
    check_evidence("required_evidence_turns", gold["required_evidence_turns"])
    check_terms("acceptable_aliases", gold["acceptable_aliases"])
    for group in gold.get("required_fact_groups", []):
        check_terms("required_fact_groups", group)
    for name, phrases in gold["forbidden_errors"].items():
        check_terms(name, phrases)
    score = score_prediction(sample, gold["primary_answer"])
    if not score.accurate or any(score.triggered_traps.values()):
        fail(f"gold_answer.primary_answer fails self-scoring, traps={score.triggered_traps}")
    return errors


def _probes(sample):
    return [
        ((turn["role"], turn["text"], session["timestamp"]), turn["turn_id"])
        for session in sample["sessions"]
        for turn in session["turns"]
        if turn["is_probe"]
    ]


def _ledger(sample, remap):
    # Supersession is encoded by status, validity dates and evidence_turns in this schema.
    return {
        rec["memory_id"]: dict(rec, evidence_turns=sorted(remap[t] for t in rec["evidence_turns"]))
        for rec in sample["gold_memory_ledger"]
    }


def validate_matched_tracks(
    track_b_samples: list[dict[str, Any]],
    track_a_samples: list[dict[str, Any]],
    *,
    allow_missing_counterpart: bool = False,
) -> ValidationReport:
    report = ValidationReport(sample_count=len(track_b_samples) + len(track_a_samples))
    by_pair_b, by_pair_a = {}, {}
    seen_ids = set()
    for label, samples, bucket in (
        ("track_b", track_b_samples, by_pair_b),
        ("track_a", track_a_samples, by_pair_a),
    ):
        for sample in samples:
            errors = validate_sample(sample, source_label=label)
            if errors:
                report.errors.extend(errors)
                continue
            sid, pid = sample["sample_id"], sample["pair_id"]
            if sample["data_track"] != label:
                report.errors.append(f"[{label}:{sid}] wrong track file")
            if sid in seen_ids:
                report.errors.append(f"[{label}] duplicate sample_id '{sid}'")
            seen_ids.add(sid)
            if pid in bucket:
                report.errors.append(f"[{label}] duplicate pair_id '{pid}'")
            bucket[pid] = sample

    for pid in sorted(by_pair_b.keys() | by_pair_a.keys()):
        prefix = f"[mirror:{pid}]"
        if pid not in by_pair_b or pid not in by_pair_a:
            missing = "B" if pid not in by_pair_b else "A"
            issues = report.warnings if allow_missing_counterpart else report.errors
            issues.append(f"{prefix} missing Track {missing} counterpart")
            continue
        report.matched_pair_count += 1
        sb, sa = by_pair_b[pid], by_pair_a[pid]
        for key in ("dimension", "language_track", "linguistic_phenomena", "query"):
            if sb[key] != sa[key]:
                report.errors.append(f"{prefix} {key} must be identical across tracks")
        ab, aa = sb["gold_answer"], sa["gold_answer"]
        for key in (
            "should_abstain",
            "primary_answer",
            "acceptable_aliases",
            "required_fact_groups",
            "forbidden_errors",
        ):
            if ab.get(key) != aa.get(key):
                report.errors.append(f"{prefix} gold_answer.{key} must match across tracks")

        pb, pa = _probes(sb), _probes(sa)
        if [sig for sig, _ in pb] != [sig for sig, _ in pa]:
            report.errors.append(f"{prefix} ordered probe role, text or timestamp mismatch")
            continue
        remap = {b: a for (_, b), (_, a) in zip(pb, pa)}
        if _ledger(sb, remap) != _ledger(sa, {a: a for a in remap.values()}):
            report.errors.append(f"{prefix} gold_memory_ledger mismatch after probe remapping")
        expected = sorted(remap[t] for t in ab["required_evidence_turns"])
        if expected != sorted(aa["required_evidence_turns"]):
            report.errors.append(f"{prefix} required_evidence_turns mismatch after probe remapping")
        turns_b, turns_a = (sum(len(x["turns"]) for x in s["sessions"]) for s in (sb, sa))
        if turns_a <= turns_b:
            report.warnings.append(
                f"{prefix} Track A turns ({turns_a}) is not greater than Track B turns ({turns_b})"
            )
    return report
