"""Offline report renderers sharing one set of analytical tables."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from html import escape

from .report import LANGUAGE, MOCK, STRATEGIES

METHODS = (
    "Accuracy requires every annotated fact group and no asserted trap. Local negation rules can miss complex phrasing.",
    "Overall rates pool observed predictions. Coverage is reported per run. Missing estimates are shown as —.",
    "Noise Δ = B − A on complete pair IDs within run. Positive values indicate lower accuracy on A.",
    "Prompt Δ = strategy − S0 on common sample IDs within track. Left is A or S0, right is B or the strategy.",
    (
        "Intervals use 1,000 paired bootstrap resamples (seed 42). McNemar p is exact, two-sided and unadjusted. "
        "Small or constant samples can yield degenerate intervals. Treat subgroup tests as exploratory."
    ),
    (
        "Labels can overlap. Cross-lingual entity mismatch denotes a misattribution trap in a cross-language item. "
        "Missed abstention denotes a failed gold abstention, including trap hits."
    ),
    (
        "Coverage averages per-item fractions of required IDs. S3 checks only bracketed answer-end citations. "
        "Ledger extraction is separate. Invalid IDs are absent from the transcript. Matching IDs do not prove entailment."
    ),
)
PERCENT = {
    "coverage",
    "ledger_evidence_coverage",
    "answer_citation_coverage",
    "accuracy",
    "fact_recall",
    "misattribution_rate",
    "stale_memory_rate",
    "pragmatic_drift_rate",
    "abstention_accuracy",
    "monolingual_accuracy",
    "cross_lingual_accuracy",
    "cross_lingual_drop",
    "track_b_accuracy",
    "track_a_accuracy",
    "noise_degradation_gap",
    "left_accuracy",
    "right_accuracy",
    "delta",
    "ci_low",
    "ci_high",
}
COLORS = ("#486783", "#cb7948", "#4275bc", "#007c72")


def stringify(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def display(key, value):
    if value is None:
        return "—"
    if key in PERCENT:
        return f"{value:.1%}"
    if key == "p_exact":
        return f"{value:.4g}"
    return str(stringify(value))


def sheets(report):
    yield "Overview", [dict(dataset_items=report["dataset_items"], **report["overall"])]
    yield "Prompt Ablation S0-S3", report["runs"]
    yield "Strategy vs S0", report["ablations"]
    yield "Track A vs B Noise Delta", report["noise"]
    yield "Dimension x Language Breakdown", report["breakdown"]
    yield "Error Attribution", report["attribution"]
    yield "Item-Level Details", report["items"]
    yield "Methods", [{"note": text} for text in (*METHODS, *report["warnings"])]


def spreadsheet(report, out):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        folder = out / "evaluation_csv"
        folder.mkdir(exist_ok=True)
        for title, rows in sheets(report):
            with (folder / (title + ".csv")).open("w", newline="", encoding="utf-8-sig") as fh:
                writer = csv.writer(fh)
                writer.writerow(["mode", *rows[0].keys()] if rows else ["mode", "note"])
                for row in rows or [{"note": "No comparison available"}]:
                    values = [stringify(v) for v in row.values()]
                    writer.writerow(
                        [
                            report["mode"],
                            *[
                                "'" + v
                                if isinstance(v, str)
                                and v.lstrip().startswith(("=", "+", "-", "@"))
                                else v
                                for v in values
                            ],
                        ]
                    )
        return folder

    wb = Workbook()
    wb.remove(wb.active)
    for title, rows in sheets(report):
        ws = wb.create_sheet(title)
        ws.freeze_panes = "B3"
        ws.sheet_view.showGridLines = False
        rows = rows or [{"note": "No comparison available"}]
        keys = list(rows[0])
        ws.append([report["mode"] + "  /  " + title])
        ws.merge_cells(start_row=1, end_row=1, start_column=1, end_column=max(3, len(keys)))
        ws.append(keys)
        for idx, key in enumerate(keys, 1):
            width = (
                90
                if key == "note"
                else 48
                if key
                in ("prediction", "query", "primary_answer", "triggered_traps", "failure_modes")
                else max(16, min(38, max([len(key)] + [len(str(r[key])) for r in rows[:50]]) + 3))
            )
            ws.column_dimensions[get_column_letter(idx)].width = width
        for row in rows:
            ws.append(
                [
                    re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v) if isinstance(v, str) else v
                    for v in map(stringify, row.values())
                ]
            )
        for idx, row in enumerate(ws.iter_rows(max_col=len(keys)), 1):
            ws.row_dimensions[idx].height = (
                52 if idx > 2 and title in ("Item-Level Details", "Methods") else 26
            )
            color = (
                ("A6461C" if report["mode"] == MOCK else "102F40")
                if idx == 1
                else ("006C66" if idx == 2 else ("F0F6F7" if idx % 2 else "FFFFFF"))
            )
            for key, cell in zip(keys, row):
                cell.fill = PatternFill("solid", fgColor=color)
                cell.font = Font(
                    name="Calibri", size=11, bold=idx <= 2, color="FFFFFF" if idx <= 2 else "183647"
                )
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                if isinstance(cell.value, str):
                    cell.data_type = "s"  # force untrusted predictions to literal cells
                if idx > 2 and key in PERCENT:
                    cell.number_format = "0.0%;[Red]-0.0%;0.0%"
                if idx > 2 and key == "p_exact":
                    cell.number_format = "0.0000E+00"
        ws.auto_filter.ref = f"A2:{get_column_letter(len(keys))}{ws.max_row}"
    path = out / "evaluation_report.xlsx"
    wb.save(path)
    return path


def markdown(report):
    lines = [
        "# Long-term memory reliability",
        "",
        f"**{report['mode']}**",
        "",
        *("- " + t for t in (*report["warnings"], *METHODS)),
    ]
    for title, rows in sheets(report):
        if title in ("Item-Level Details", "Methods") or not rows:
            continue
        lines.extend(
            ["", "## " + title, "", "| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
        )
        for row in rows:
            lines.append(
                "| "
                + " | ".join(
                    escape(display(k, v)).replace("|", "\\|").replace("\n", " ")
                    for k, v in row.items()
                )
                + " |"
            )
    return "\n".join(lines) + "\n"


def svg(title, height, elements):
    return (
        f'<svg viewBox="0 0 660 {height}" role="img" aria-label="{escape(title)}">'
        f"<title>{escape(title)}</title>{''.join(elements)}</svg>"
    )


def text(x, y, label, anchor="start", color="#294554"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}">{escape(str(label))}</text>'
    )


def charts(report, model):
    runs = {r["strategy"]: r for r in report["runs"] if r["model"] == model}
    noise = {
        r["strategy"]: r
        for r in report["noise"]
        if r["model"] == model and r["dimension"] == r["language"] == "All"
    }
    bars, slopes = [], []
    for pct in (0, 25, 50, 75, 100):
        y = 228 - pct * 1.8
        for layer in (bars, slopes):
            layer.extend(
                [
                    text(44, y + 4, str(pct) + "%", "end"),
                    f'<path d="M52 {y}H648" stroke="#dce6eb"/>',
                ]
            )
    for j, s in enumerate(STRATEGIES):
        color = COLORS[j]
        bars.extend(
            [
                f'<rect x="{146 * j + 65}" y="10" width="12" height="12" fill="{color}"/>',
                text(146 * j + 84, 21, s),
            ]
        )
        for i, metric in enumerate(("accuracy", "fact_recall", "abstention_accuracy")):
            x = 62 + 200 * i + j * 46
            value = runs.get(s, {}).get(metric)
            h = 180 * (value or 0)
            bars.extend(
                [
                    f'<rect x="{x}" y="{228 - h}" width="36" height="{h}" rx="3" fill="{color}"/>',
                    text(x + 18, 221 - h, f"{value:.0%}" if value is not None else "—", "middle"),
                ]
            )
        r = noise.get(s, {})
        x = 73 + 148 * j
        slopes.append(text(x + 50, 251, s + "  ·  " + display("delta", r.get("delta")), "middle"))
        if r.get("n"):
            a, b = r["left_accuracy"], r["right_accuracy"]
            yb, ya = 228 - b * 180, 228 - a * 180
            slopes.append(
                f'<path d="M{x} {yb} L{x + 100} {ya}" stroke="{color}" stroke-width="3"/>'
            )
            for xx, y, value in ((x, yb, b), (x + 100, ya, a)):
                slopes.extend(
                    [
                        f'<circle cx="{xx}" cy="{y}" r="5" fill="{color}"/>',
                        text(xx, y - 10, f"{value:.0%}", "middle"),
                    ]
                )
    for i, label in enumerate(("Accuracy", "Fact recall", "Abstention")):
        bars.append(text(149 + i * 200, 251, label, "middle"))
    return (
        "<h3>"
        + escape(model)
        + '</h3><div class="charts"><div><b>Prompt strategy</b>'
        + svg("S0–S3 grouped accuracy", 264, bars)
        + "</div><div><b>Matched accuracy · B → A and Δ</b>"
        + svg("Context noise degradation", 264, slopes)
        + "</div></div>"
    )


def heatmap(items):
    cells, hits = Counter(), Counter()
    for row in items:
        key = row["dimension"], row["language_track"]
        cells[key] += 1
        hits[key] += row["accurate"]
    marks = []
    for col, language in enumerate(LANGUAGE):
        x = 222 + 109 * col
        marks.append(text(x + 51, 21, language, "middle"))
        for i, d in enumerate(sorted({k[0] for k in cells})):
            y = 34 + 46 * i
            if not col:
                marks.append(text(6, y + 25, d.replace("_", " ")))
            n = cells[d, language]
            rate = hits[d, language] / n if n else None
            opacity = 0.1 + 0.9 * rate if n else 0
            marks.extend(
                [
                    (
                        f'<rect x="{x}" y="{y}" width="102" height="40" fill="#006b65" '
                        f'fill-opacity="{opacity}" rx="4"/>'
                    ),
                    text(
                        x + 51,
                        y + 25,
                        f"{rate:.0%} · {n}" if n else "—",
                        "middle",
                        "#fff" if opacity > 0.57 else "#173946",
                    ),
                ]
            )
    return svg("Dimension by language accuracy", 42 + 46 * len({k[0] for k in cells}), marks)


def table(rows, keys, identity=""):
    if not rows:
        return "<p>No observations.</p>"
    head = "".join("<th>" + escape(k.replace("_", " ")) + "</th>" for k in keys)
    body = "".join(
        "<tr>" + "".join("<td>" + escape(display(k, row[k])) + "</td>" for k in keys) + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table id="{identity}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


STYLE = """
*{box-sizing:border-box}body{background:#f1f5f6;margin:0;color:#173748;font:15px/1.6 system-ui,"PingFang SC","Hiragino Sans",sans-serif}
main{max-width:1320px;margin:auto;padding:36px 4%}header{border-top:5px solid #00776e;padding:28px 0}h1{font:600 clamp(30px,4vw,54px)/1.12 Georgia,serif;margin:14px 0}
h2{font-size:23px;margin:0 0 12px}h3{font-size:18px}h3,td{overflow-wrap:anywhere}p{color:#456271}
section{background:white;border:1px solid #dbe6eb;padding:22px;margin:18px 0;border-radius:12px}
.charts,.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.cards{grid-template-columns:repeat(4,1fr)}
.cards strong{display:block;font-size:30px;font-weight:600}.cards div{padding:15px;background:#133a4c;color:white;border-radius:10px}
svg{display:block;width:100%;max-width:850px;font:13px system-ui;margin:12px auto}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:10px;text-align:left;border-bottom:1px solid #dbe6eb;min-width:70px;max-width:370px}th{background:#edf3f4;color:#224b5d;white-space:nowrap}tbody tr:hover{background:#edf7f4}
input,select{padding:9px;border-radius:6px;border:1px solid #bacfd7;font:inherit;margin:4px;max-width:100%}
mark{background:#ffe7c3;color:#82350d;font-weight:bold;display:block;padding:10px;overflow-wrap:anywhere}
@media(max-width:850px){.charts{display:block}.cards{grid-template-columns:1fr 1fr}section{padding:12px}}
@page{size:A4 landscape;margin:12mm}
@media print{body,main{background:white;padding:0;font-size:10pt}*{print-color-adjust:exact;-webkit-print-color-adjust:exact}
section{border:0;padding:0}.scroll{overflow:visible}table{table-layout:fixed;font-size:7pt}td,th{white-space:normal;min-width:0;overflow-wrap:anywhere;padding:3px}
svg,.charts,tr,.cards{break-inside:avoid}h2,h3{break-after:avoid}input,select{display:none}mark{position:fixed;top:-11mm;padding:1px}}
"""
SCRIPT = """
const q=document.querySelector('#find'),m=document.querySelector('#model'),s=document.querySelector('#strategy');
function filter(){
 let n=0;
 document.querySelectorAll('#failures tbody tr').forEach(row=>{
  row.hidden=!!((m.value && row.cells[0].textContent!==m.value)||(s.value && row.cells[1].textContent!==s.value)||
    !row.textContent.toLowerCase().includes(q.value.toLowerCase()));
  if(!row.hidden)n++;
 });
 document.querySelector('#count').textContent=n+' shown';
}
[q,m,s].forEach(node=>node.addEventListener('input',filter));filter();
"""


def html(report):
    overall = report["overall"]
    models = sorted({r["model"] for r in report["runs"]})
    label = (
        "<mark>" + MOCK + " · Synthetic predictions for pipeline checks only</mark>"
        if report["mode"] == MOCK
        else ""
    )
    failures = [r for r in report["items"] if r["failure_modes"]]
    runs = [
        "model",
        "strategy",
        "count",
        "coverage",
        "accuracy",
        "fact_recall",
        "misattribution_rate",
        "stale_memory_rate",
        "abstention_accuracy",
        "pragmatic_drift_rate",
        "cross_lingual_drop",
        "ledger_evidence_coverage",
        "answer_citation_coverage",
        "invalid_citation_ids",
        "unmatched_sample_ids",
    ]
    stats = ["n", "left_accuracy", "right_accuracy", "delta", "ci_low", "ci_high", "p_exact"]
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{report['mode']} · Memory reliability</title><style>{STYLE}</style><main>{label}",
        "<header>RESEARCH REPORT　 /　 ZH · JA · ZH-JA<h1>Long-term memory reliability</h1>",
        f"{len(models)} models　 ·　 {report['dataset_items']} dataset items　 ·　 {len(report['runs'])} observed runs</header>",
        '<div class="cards">',
    ]
    for k in ("count", "accuracy", "matched_pairs", "noise_degradation_gap"):
        title = {
            "count": "Predictions",
            "matched_pairs": "Pair comparisons",
            "accuracy": "Pooled accuracy",
            "noise_degradation_gap": "Matched Δ noise",
        }[k]
        parts.append(f"<div>{title}<strong>{display(k, overall[k])}</strong></div>")
    parts.extend(
        [
            "</div><section><h2>01　Prompt ablation</h2>",
            table(report["runs"], runs),
            *[charts(report, model) for model in models],
            "<p>— indicates an unavailable estimate. Positive Δ noise indicates lower Track A accuracy.</p>",
            "</section><section><h2>02　Paired inference</h2><h3>Strategy gain over S0 · within track</h3>",
            table(report["ablations"], ["model", "strategy", "data_track", *stats]),
            "<h3>Context noise · B minus A</h3>",
            table(
                [r for r in report["noise"] if r["dimension"] == r["language"] == "All"],
                ["model", "strategy", *stats],
            ),
            "</section><section><h2>03　Dimension × language</h2><p>Pooled accuracy · observed predictions per cell</p>",
            heatmap(report["items"]),
            "<details><summary>Matched noise by dimension and language</summary>",
            table(
                [r for r in report["noise"] if r["dimension"] != "All" or r["language"] != "All"],
                ["model", "strategy", "dimension", "language", *stats],
            ),
            "</details></section><section><h2>04　Failure review</h2>",
            table(
                [r for r in report["attribution"] if r["count"]],
                ["model", "strategy", "failure_mode", "count"],
            ),
            "<p>Includes citation gaps on otherwise correct answers. Labels may overlap.</p>",
        ]
    )
    for key, values in (("model", models), ("strategy", STRATEGIES)):
        parts.append(
            f'<select aria-label="{key}" id="{key}"><option value="">All {key}s</option>'
            + "".join(f'<option value="{escape(v)}">{escape(v)}</option>' for v in values)
            + "</select>"
        )
    parts.extend(
        [
            '<input type="search" id="find" placeholder="Search predictions, IDs or labels" aria-label="Search failures"><span id="count"></span>',
            table(
                failures,
                [
                    "model",
                    "strategy",
                    "sample_id",
                    "language_track",
                    "accurate",
                    "failure_modes",
                    "prediction",
                    "missing_evidence",
                    "ledger_evidence_coverage",
                    "answer_citation_coverage",
                    "invalid_citation_ids",
                ],
                "failures",
            ),
            "</section><section><h2>Methods &amp; limitations</h2><ul>",
            *["<li>" + escape(x) + "</li>" for x in (*report["warnings"], *METHODS)],
            f"</ul></section></main><script>{SCRIPT}</script></html>",
        ]
    )
    return "".join(parts)


def publish(report, out):
    out.mkdir(exist_ok=True, parents=True)
    files = [spreadsheet(report, out)]
    for name, data in (
        ("evaluation_summary.json", json.dumps(report, ensure_ascii=False, indent=2)),
        ("evaluation_report.md", markdown(report)),
        ("evaluation_report.html", html(report)),
    ):
        path = out / name
        path.write_text(data, encoding="utf-8")
        files.append(path)
    return files
