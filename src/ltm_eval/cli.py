"""Command-line interface for llm-memory-eval."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ltm_eval import report as report_engine
from ltm_eval import workbench
from ltm_eval.exporter import (
    build_preview_rows,
    estimate_char_count,
    export_rows_xlsx_or_csv,
)
from ltm_eval.metrics import score_prediction, summarize_runs, summarize_scores
from ltm_eval.schema_validator import load_jsonl, validate_matched_tracks


def cmd_validate(args: argparse.Namespace) -> int:
    track_b = load_jsonl(Path(args.track_b))
    track_a = load_jsonl(Path(args.track_a))
    report = validate_matched_tracks(track_b, track_a)

    print(f"Validated {report.sample_count} samples ({report.matched_pair_count} matched pairs).")
    if report.warnings:
        print(f"\nWarnings ({len(report.warnings)}):")
        for w in report.warnings:
            print(f"  - {w}")
    if report.errors:
        print(f"\nErrors ({len(report.errors)}):")
        for e in report.errors:
            print(f"  - {e}")
        return 1
    print("PASS: All schema, zero-distillation, license, and mirror invariants satisfied.")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    track_b = load_jsonl(Path(args.track_b))
    track_a = load_jsonl(Path(args.track_a))

    def track_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
        if not samples:
            return {"count": 0}
        dims = Counter(s["dimension"] for s in samples)
        langs = Counter(s["language_track"] for s in samples)
        avg_turns = round(
            sum(sum(len(sess["turns"]) for sess in s["sessions"]) for s in samples) / len(samples),
            1,
        )
        avg_chars = round(sum(estimate_char_count(s) for s in samples) / len(samples), 1)
        avg_time = round(
            sum(s["provenance"]["author_time_minutes"] for s in samples) / len(samples),
            1,
        )
        return {
            "count": len(samples),
            "by_dimension": dict(dims),
            "by_language_track": dict(langs),
            "avg_turns": avg_turns,
            "avg_chars": avg_chars,
            "avg_author_minutes": avg_time,
        }

    summary = {
        "track_b_handcrafted": track_summary(track_b),
        "track_a_grafted": track_summary(track_a),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_export_preview(args: argparse.Namespace) -> int:
    samples = load_jsonl(Path(args.track_b)) + load_jsonl(Path(args.track_a))
    rows = build_preview_rows(samples)
    written = export_rows_xlsx_or_csv(rows, Path(args.out))
    print(f"Exported {len(rows)} rows to {written}")
    return 0


def cmd_kappa(args: argparse.Namespace) -> int:
    with Path(args.csv_path).open("r", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    results = workbench.agreement(rows)
    print(json.dumps({"rows": len(rows), **results}, ensure_ascii=False, indent=2))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    b, a = load_jsonl(Path(args.track_b)), load_jsonl(Path(args.track_a))
    validation = validate_matched_tracks(b, a)
    if not validation.ok:
        raise ValueError("\n".join(validation.errors))
    samples = {s["sample_id"]: s for s in b + a}
    runs = defaultdict(dict)
    unknown = set()
    for row in load_jsonl(Path(args.predictions)):
        sid = row["sample_id"]
        if not isinstance(sid, str) or not isinstance(row.get("prediction"), str):
            raise TypeError("Expected string sample_id and prediction")
        if sid not in samples:
            unknown.add(sid)
            continue
        model = row.get("model", "")
        if not isinstance(model, str):
            raise TypeError("Expected string model")
        strategy = report_engine.canonical_strategy(row["strategy"]) if "strategy" in row else ""
        run = runs[model, strategy]
        if sid in run:
            raise ValueError(f"Duplicate prediction for {model} / {strategy} / {sid}")
        run[sid] = score_prediction(samples[sid], row["prediction"])

    summary = summarize_runs(runs, samples)
    summary["unknown_sample_ids"] = sorted(unknown)
    summary["runs"] = [
        dict(model=model, strategy=strategy, **summarize_scores(list(group.values()), samples))
        for (model, strategy), group in sorted(runs.items())
    ]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ltm-eval", description="Zero-distillation LTM eval CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate Track B and Track A JSONL files")
    p_val.add_argument("--track-b", required=True)
    p_val.add_argument("--track-a", required=True)
    p_val.set_defaults(func=cmd_validate)

    p_stats = sub.add_parser("stats", help="Print dataset quota and Track A vs Track B stats")
    p_stats.add_argument("--track-b", required=True)
    p_stats.add_argument("--track-a", required=True)
    p_stats.set_defaults(func=cmd_stats)

    p_exp = sub.add_parser("export-preview", help="Export dataset preview table to CSV/XLSX")
    p_exp.add_argument("--track-b", required=True)
    p_exp.add_argument("--track-a", required=True)
    p_exp.add_argument("--out", required=True)
    p_exp.set_defaults(func=cmd_export_preview)

    p_kap = sub.add_parser("kappa", help="Compute Cohen's Kappa from blind re-annotation CSV")
    p_kap.add_argument("--csv", dest="csv_path", required=True)
    p_kap.set_defaults(func=cmd_kappa)

    p_score = sub.add_parser("score", help="Score a prediction JSONL file deterministically")
    p_score.add_argument("--track-b", required=True)
    p_score.add_argument("--track-a", required=True)
    p_score.add_argument("--predictions", required=True)
    p_score.set_defaults(func=cmd_score)

    p_work = sub.add_parser("workbench", help="Serve the local human annotation workbench")
    p_work.add_argument("--track-b", required=True)
    p_work.add_argument("--track-a", required=True)
    p_work.add_argument("--iaa-csv", default=workbench.IAA)
    p_work.add_argument("--quota", default=workbench.QUOTA)
    p_work.add_argument("--host", default="127.0.0.1")
    p_work.add_argument("--port", type=int, default=8765)
    p_work.add_argument("--blind-only", action="store_true", help="Serve only blind annotation")
    p_work.set_defaults(func=workbench.serve)

    p_report = sub.add_parser("report", help="Analyze matched prediction runs")
    p_report.add_argument("--track-b")
    p_report.add_argument("--track-a")
    p_report.add_argument(
        "--predictions",
        nargs="+",
        action="extend",
        help="Runner JSONL files, directories or JSON manifests",
    )
    p_report.add_argument("--out-dir")
    p_report.add_argument(
        "--demo-mock", action="store_true", help="Verify outputs using marked fixtures"
    )
    p_report.set_defaults(func=report_engine.generate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
