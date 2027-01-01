#!/usr/bin/env python3
"""Offline verifier and report builder for the v0.2 human-authored counterfactual pilot.

Recomputes deterministic rule scores (v2.1) from the sanitized prediction archive
`data/v0_2_human/pilot_predictions_deepseek_v32.jsonl`, checks agreement and Cohen's kappa
against `data/v0_2_human/pilot_human_audit.jsonl`, and verifies counterfactual family
consistency without calling any external API.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ltm_eval import metrics
from ltm_eval.schema_validator import load_jsonl, validate_sample

DATA_PATH = ROOT / "data" / "v0_2_human" / "track_b.jsonl"
PRED_PATH = ROOT / "data" / "v0_2_human" / "pilot_predictions_deepseek_v32.jsonl"
AUDIT_PATH = ROOT / "data" / "v0_2_human" / "pilot_human_audit.jsonl"
REPORT_JSON = ROOT / "docs" / "v0_2_human_pilot_report.json"
REPORT_MD = ROOT / "docs" / "v0_2_human_pilot_report.md"

STRATEGY_ORDER = (
    "S0_raw_context",
    "S1_naive_summary",
    "S2_structured_ledger",
    "S3_conflict_crosslingual_gated",
)


def _confusion(pred_flags: list[bool], gold_flags: list[bool]) -> dict[str, Any]:
    tp = sum(p and g for p, g in zip(pred_flags, gold_flags))
    fp = sum(p and not g for p, g in zip(pred_flags, gold_flags))
    fn = sum((not p) and g for p, g in zip(pred_flags, gold_flags))
    tn = sum((not p) and (not g) for p, g in zip(pred_flags, gold_flags))
    agg = metrics.agreement_stats(
        ["pass" if p else "fail" for p in pred_flags],
        ["pass" if g else "fail" for g in gold_flags],
    )
    return {
        "n": len(pred_flags),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
        "observed_agreement": agg["observed_agreement"],
        "cohens_kappa": agg["kappa"],
    }


def compute_pilot_summary(
    data_path: Path = DATA_PATH,
    pred_path: Path = PRED_PATH,
    audit_path: Path = AUDIT_PATH,
) -> dict[str, Any]:
    """Validate dataset, rescore every archived prediction, and verify human audit alignment."""
    samples = load_jsonl(data_path)
    if len(samples) != 8:
        raise ValueError(f"Expected 8 samples in {data_path}, found {len(samples)}")
    for sample in samples:
        errors = validate_sample(sample, source_label="v0_2_track_b")
        if errors:
            raise ValueError(f"Invalid v0.2 sample {sample.get('sample_id')}: {errors}")
        if not sample["provenance"].get("distillation_free", False):
            raise ValueError(f"{sample['sample_id']} must be distillation_free=true")
        if sample["provenance"].get("llm_generated_dialogue", True):
            raise ValueError(f"{sample['sample_id']} must have llm_generated_dialogue=false")

    smap = {s["sample_id"]: s for s in samples}
    families: dict[str, list[str]] = defaultdict(list)
    for s in samples:
        families[s["scenario_family_id"]].append(s["sample_id"])
    for fam, sids in families.items():
        if len(sids) != 2:
            raise ValueError(f"Counterfactual family {fam} expected 2 items, found {sids}")

    preds = load_jsonl(pred_path)
    audits = load_jsonl(audit_path)
    if len(preds) != len(audits) or not preds:
        raise ValueError(f"Prediction count ({len(preds)}) != audit count ({len(audits)})")

    pred_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in preds:
        if row.get("sample_id") not in smap:
            raise ValueError(f"Unknown sample_id in predictions: {row.get('sample_id')}")
        key = (row["strategy"], row["sample_id"])
        if key in pred_by_key:
            raise ValueError(f"Duplicate prediction key {key}")
        # Guard against accidentally archiving private proxy URLs or API keys
        serialized = json.dumps(row, ensure_ascii=False)
        if "sk-" in serialized or "http://" in serialized or "https://" in serialized:
            raise ValueError(f"Potential secret or raw URL leaked in public archive for {key}")
        pred_by_key[key] = row

    audit_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in audits:
        key = (row["strategy"], row["sample_id"])
        if key in audit_by_key:
            raise ValueError(f"Duplicate audit key {key}")
        if key not in pred_by_key:
            raise ValueError(f"Audit key {key} missing from predictions")
        audit_by_key[key] = row

    if set(pred_by_key) != set(audit_by_key):
        raise ValueError("Prediction keys and audit keys do not match")

    per_strategy: dict[str, Any] = {}
    all_v20: list[bool] = []
    all_v21: list[bool] = []
    all_human: list[bool] = []
    complete_v20: list[bool] = []
    complete_v21: list[bool] = []
    complete_human: list[bool] = []
    discrepancy_counts: Counter[str] = Counter()
    model_error_counts: Counter[str] = Counter()
    zh_to_jp_lang_drift = {"total_runs": 0, "drifted_to_zh": 0}
    zero_anaphora_pair005 = {"total_runs": 0, "human_correct": 0}

    for strat in STRATEGY_ORDER:
        strat_keys = [
            (strat, s["sample_id"])
            for s in samples
            if (strat, s["sample_id"]) in pred_by_key
        ]
        if not strat_keys:
            continue
        complete = len(strat_keys) == len(samples)
        s_v20, s_v21, s_hum = [], [], []
        by_sid: dict[str, dict[str, bool]] = {}
        for key in strat_keys:
            _, sid = key
            sample = smap[sid]
            pred = pred_by_key[key]
            audit = audit_by_key[key]
            sc = metrics.score_prediction(sample, pred["prediction"])
            if sc.accurate != audit["rule_v21_accurate"]:
                raise ValueError(
                    f"Recomputed v2.1 score ({sc.accurate}) != archived audit "
                    f"({audit['rule_v21_accurate']}) for {key}"
                )
            v20_acc = bool(audit["rule_v20_accurate"])
            v21_acc = bool(sc.accurate)
            hum_acc = bool(audit["human_accurate"])
            s_v20.append(v20_acc)
            s_v21.append(v21_acc)
            s_hum.append(hum_acc)
            by_sid[sid] = {"v20": v20_acc, "v21": v21_acc, "human": hum_acc}

            all_v20.append(v20_acc)
            all_v21.append(v21_acc)
            all_human.append(hum_acc)
            if complete:
                complete_v20.append(v20_acc)
                complete_v21.append(v21_acc)
                complete_human.append(hum_acc)

            if audit.get("scorer_v20_discrepancy"):
                discrepancy_counts[audit["scorer_v20_discrepancy"]] += 1
            if not hum_acc and audit.get("model_error_category"):
                model_error_counts[audit["model_error_category"]] += 1
            if sample["language_track"] == "zh_to_jp":
                zh_to_jp_lang_drift["total_runs"] += 1
                if not audit["response_language_match"]:
                    zh_to_jp_lang_drift["drifted_to_zh"] += 1
            if sid == "PAIR-005-B":
                zero_anaphora_pair005["total_runs"] += 1
                if hum_acc:
                    zero_anaphora_pair005["human_correct"] += 1

        # Counterfactual family consistency (only families where both cf_a & cf_b were evaluated)
        eval_families = [
            fam for fam, sids in sorted(families.items()) if all(sid in by_sid for sid in sids)
        ]
        fam_both_human = [
            fam for fam in eval_families if all(by_sid[sid]["human"] for sid in families[fam])
        ]
        fam_both_v21 = [
            fam for fam in eval_families if all(by_sid[sid]["v21"] for sid in families[fam])
        ]

        per_strategy[strat] = {
            "evaluated": len(strat_keys),
            "total_dataset": len(samples),
            "complete": complete,
            "rule_v20_correct": sum(s_v20),
            "rule_v20_accuracy": round(sum(s_v20) / len(s_v20), 4),
            "rule_v21_correct": sum(s_v21),
            "rule_v21_accuracy": round(sum(s_v21) / len(s_v21), 4),
            "human_correct": sum(s_hum),
            "human_accuracy": round(sum(s_hum) / len(s_hum), 4),
            "evaluated_families": eval_families,
            "family_both_correct_human": len(fam_both_human),
            "family_both_correct_v21": len(fam_both_v21),
            "passed_families_human": fam_both_human,
        }

    return {
        "dataset": "data/v0_2_human/track_b.jsonl",
        "model": "deepseek/deepseek-v3.2",
        "scorer_version": metrics.SCORER_VERSION,
        "distillation_free": True,
        "dataset_items": len(samples),
        "counterfactual_families": len(families),
        "total_evaluated_runs": len(all_human),
        "complete_strategies": [k for k, v in per_strategy.items() if v["complete"]],
        "partial_strategies": {
            k: {
                "evaluated": v["evaluated"],
                "total": v["total_dataset"],
                "reason": "OpenAI-compatible proxy free quota exhausted at 50 requests/24h (HTTP 429)",
            }
            for k, v in per_strategy.items()
            if not v["complete"]
        },
        "strategies": per_strategy,
        "complete_strategies_aggregate": {
            "runs": len(complete_human),
            "human_correct": sum(complete_human),
            "human_accuracy": round(sum(complete_human) / len(complete_human), 4),
            "rule_v20_vs_human": _confusion(complete_v20, complete_human),
            "rule_v21_vs_human": _confusion(complete_v21, complete_human),
        },
        "all_runs_scorer_calibration": {
            "runs": len(all_human),
            "rule_v20_vs_human": _confusion(all_v20, all_human),
            "rule_v21_vs_human": _confusion(all_v21, all_human),
            "v20_discrepancy_breakdown": dict(sorted(discrepancy_counts.items())),
        },
        "diagnostic_findings": {
            "japanese_zero_anaphora_pair005": zero_anaphora_pair005,
            "zh_to_jp_response_language_drift": zh_to_jp_lang_drift,
            "model_error_breakdown": dict(sorted(model_error_counts.items())),
        },
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Render concise human-readable Markdown summary directly from computed JSON."""
    lines = [
        "# v0.2 Human-Authored Counterfactual Pilot Report (`deepseek/deepseek-v3.2`)",
        "",
        "> **Scope & Honesty Notice**: This is a small-scale pilot (`n = 8` pristine, zero-distillation, human-authored counterfactual Track B probes across 4 minimal-edit families `FAM-003`–`FAM-006`). It is designed to expose concrete failure mechanisms and calibrate the deterministic rule scorer—not to claim statistical significance across models. `S0`, `S1`, and `S2` completed all `8/8` items (`24` complete runs); `S3` completed `4/8` (`FAM-003` & `FAM-004` only) before the proxy's 50-request/24h free quota returned `HTTP 429` and is reported separately.",
        "",
        "Offline verification command:",
        "```bash",
        "python3 scripts/audit_v02_pilot.py --verify",
        "```",
        "",
        "## 1. Per-Strategy Results (`S0`–`S2` Complete `8/8`; `S3` Partial `4/8`)",
        "",
        "| Strategy | Coverage | Human Audit Accuracy | Counterfactual Families (Both `cf_a` & `cf_b` Right, Human) | Rule `v2.0` (Pre-Fix) | Rule `v2.1` (General Fix) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for strat in STRATEGY_ORDER:
        st = summary["strategies"][strat]
        cov = f"{st['evaluated']}/{st['total_dataset']}" + ("" if st["complete"] else " (partial)")
        fam_n = len(st["evaluated_families"])
        lines.append(
            f"| `{strat}` | {cov} | **{st['human_correct']}/{st['evaluated']} ({st['human_accuracy']*100:.1f}%)** "
            f"| {st['family_both_correct_human']}/{fam_n} | {st['rule_v20_correct']}/{st['evaluated']} ({st['rule_v20_accuracy']*100:.1f}%) "
            f"| {st['rule_v21_correct']}/{st['evaluated']} ({st['rule_v21_accuracy']*100:.1f}%) |"
        )

    cal = summary["all_runs_scorer_calibration"]
    v20 = cal["rule_v20_vs_human"]
    v21 = cal["rule_v21_vs_human"]
    za = summary["diagnostic_findings"]["japanese_zero_anaphora_pair005"]
    ld = summary["diagnostic_findings"]["zh_to_jp_response_language_drift"]

    lines += [
        "",
        "## 2. Four Empirical Findings",
        "",
        f"1. **Japanese Zero-Anaphora Attribution Barrier (`PAIR-005-B`: `{za['human_correct']}/{za['total_runs']}` across `S0`–`S3`)**: Even with full raw context (`S0`), `deepseek/deepseek-v3.2` failed to resolve the omitted Japanese subject (`高橋先輩` in S1 → `水曜に直接会うのはちょっと厳しいらしくて、オンラインに変えたいって言ってた` in S2), answering *\"无法确认是谁提出的\"*. In the minimal-edit counterfactual (`PAIR-006-B`, explicit `私のほうが`), `S0` and `S2` both succeeded.",
        "2. **Memory Compression Tax on Attribution & Nuance (`S0 7/8 → S1 6/8 = S2 6/8`; `S3` partial `1/4`)**: Two-stage prose summarization (`S1`) and rigid JSON extraction (`S2`/`S3`) actively discarded non-schematized attribution and stance details—`S1` dropped user availability on `PAIR-006-B`, `S2` dropped Tanaka's deferral reply (`S2-T1`) and inverted the proposal sender on `PAIR-003-B`, and `S3` collapsed the meeting schema so both `PAIR-005-B` and `PAIR-006-B` failed.",
        f"3. **Cross-Lingual Response Language Drift (`FAM-005`, `zh_to_jp`)**: On all `6/6` complete runs across `S0`–`S2`, `deepseek/deepseek-v3.2` got the partial attribute overwrites (`3月22日`+`藏蓝` / `3月15日`+`朱红`) factually right and resisted the `S3` recency distractor (`《山海小志》`), but drifted into Chinese replies on **`{ld['drifted_to_zh']}/{ld['total_runs']}`** Japanese queries.",
        "4. **Rule-Scorer Calibration Audit (`v2.0` → `v2.1` → Human)**: Running on live frontier outputs (without altering a single pre-registered alias in `data/v0_2_human/track_b.jsonl`) exposed five universal rule-scorer bug classes—Markdown `**bold**` splitting keywords, Chinese A-not-A interrogative substrings (`有没有X`, `能不能X`), quoted question-echo headers (`...吗？`, `关于“按原计划推进”`) causing both false negatives and a false positive, epistemic negation (`无法确认...`), and transition past-tense markers (`最初`, `从X改为Y`).",
        "",
        "## 3. Deterministic Rule Scorer vs. Human Audit Calibration (`n = 28` runs)",
        "",
        "| Scorer Version | Agreement | Cohen's κ | TP / FP / FN / TN | Precision | Recall |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| `v2.0` (frozen pre-pilot) | {v20['observed_agreement']*100:.1f}% ({v20['tp']+v20['tn']}/{v20['n']}) | {v20['cohens_kappa']} | {v20['tp']} / {v20['fp']} / {v20['fn']} / {v20['tn']} | {v20['precision']} | {v20['recall']} |",
        f"| `v2.1` (general linguistic/format fixes only) | **{v21['observed_agreement']*100:.1f}% ({v21['tp']+v21['tn']}/{v21['n']})** | **{v21['cohens_kappa']}** | {v21['tp']} / {v21['fp']} / {v21['fn']} / {v21['tn']} | **{v21['precision']}** | {v21['recall']} |",
        "",
        "All 8 remaining `v2.1` false negatives (`0` false positives, `100%` precision) stem from valid semantic paraphrases (e.g., *\"应避免点这两类食物\"*, *\"川菜通常辛辣，应避免\"*) against untouched pre-registered keyword lists—empirically demonstrating why `llm-memory-eval` pairs deterministic rule checks with human blind-audit calibration.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or generate v0.2 human pilot audit report.")
    parser.add_argument("--verify", action="store_true", help="Verify committed JSON matches recomputed audit.")
    parser.add_argument("--write", action="store_true", help="Write docs/v0_2_human_pilot_report.{json,md}.")
    args = parser.parse_args()

    summary = compute_pilot_summary()
    if args.write:
        REPORT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        REPORT_MD.write_text(render_markdown(summary), encoding="utf-8")
        print(f"Wrote {REPORT_JSON} and {REPORT_MD}")

    if args.verify or not args.write:
        if not REPORT_JSON.exists():
            raise FileNotFoundError(f"Missing committed report {REPORT_JSON}")
        committed = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        if committed != summary:
            raise ValueError("Committed docs/v0_2_human_pilot_report.json does not match recomputed audit")
        print(
            f"VERIFIED v0.2 pilot ({summary['total_evaluated_runs']} runs, scorer={summary['scorer_version']}): "
            f"v2.1 agreement={summary['all_runs_scorer_calibration']['rule_v21_vs_human']['observed_agreement']}, "
            f"kappa={summary['all_runs_scorer_calibration']['rule_v21_vs_human']['cohens_kappa']}, "
            f"fp={summary['all_runs_scorer_calibration']['rule_v21_vs_human']['fp']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
