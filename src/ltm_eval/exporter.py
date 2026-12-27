"""Export dataset previews and evaluation summaries to Excel-ready CSV / XLSX."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def estimate_char_count(sample: dict[str, Any]) -> int:
    return sum(len(turn["text"]) for sess in sample["sessions"] for turn in sess["turns"])


def build_preview_rows(samples: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for s in samples:
        total_turns = sum(len(sess["turns"]) for sess in s["sessions"])
        probe_turns = sum(
            1 for sess in s["sessions"] for t in sess["turns"] if t.get("is_probe")
        )
        upstream_names = ", ".join(
            f"{u['dataset']}({u['license']})" for u in s["provenance"]["upstream_sources"]
        ) or "None (100% Human Original)"
        rows.append(
            {
                "sample_id": s["sample_id"],
                "pair_id": s["pair_id"],
                "data_track": s["data_track"],
                "dimension": s["dimension"],
                "language_track": s["language_track"],
                "linguistic_phenomena": "; ".join(s["linguistic_phenomena"]),
                "sessions": len(s["sessions"]),
                "total_turns": total_turns,
                "probe_turns": probe_turns,
                "char_length": estimate_char_count(s),
                "author_time_min": s["provenance"]["author_time_minutes"],
                "upstream_sources": upstream_names,
                "query_date": s["query"]["timestamp"],
                "query_text": s["query"]["text"],
                "should_abstain": s["gold_answer"]["should_abstain"],
                "primary_answer": s["gold_answer"]["primary_answer"],
                "required_evidence": ", ".join(s["gold_answer"]["required_evidence_turns"]),
                "review_status": s["provenance"]["review_status"],
            }
        )
    return rows


def export_rows_csv(rows: Sequence[dict[str, Any]], out_path: Path) -> Path:
    """Write UTF-8-SIG CSV so Excel on macOS/Windows opens ZH/JA characters cleanly."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_path.write_text("", encoding="utf-8-sig")
        return out_path
    fieldnames = list(rows[0].keys())
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def export_rows_xlsx_or_csv(rows: Sequence[dict[str, Any]], out_path: Path) -> Path:
    """Write .xlsx if openpyxl is installed and suffix is .xlsx; otherwise write UTF-8-SIG CSV."""
    if out_path.suffix.lower() != ".xlsx":
        return export_rows_csv(rows, out_path)
    try:
        import openpyxl  # type: ignore
    except ImportError:
        fallback = out_path.with_suffix(".csv")
        return export_rows_csv(rows, fallback)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Benchmark Preview"
    if rows:
        headers = list(rows[0].keys())
        ws.append(headers)
        for row in rows:
            ws.append([row[h] for h in headers])
    wb.save(out_path)
    return out_path
