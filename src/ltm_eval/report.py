"""Matched evaluation. The unit of a noise comparison is one scenario in one run."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from . import metrics
from .schema_validator import load_jsonl, project_file, validate_matched_tracks

MOCK = "MOCK_PIPELINE_VERIFICATION"
DEMO_DIR = Path("outputs/demo_report")
EXEMPLARS = Path("data/exemplars")
LANGUAGE = {"zh_mono": "ZH", "jp_mono": "JA", "jp_to_zh": "ZH-JA", "zh_to_jp": "ZH-JA"}


def _strategy_names():
    """Read only the strategy keys in this mapping-style YAML without a YAML dependency."""
    text = project_file("configs/prompt_strategies.yaml").read_text(encoding="utf-8")
    names = re.findall(r"^  ((S\d+)_[a-z0-9_]+):[ \t]*(?:#.*)?$", text, re.MULTILINE)
    if not names or len({short for _, short in names}) != len(names):
        raise ValueError("Missing or duplicate strategy codes in prompt_strategies.yaml")
    return {key: code for name, code in names for key in (code, name)}


STRATEGY_NAMES = _strategy_names()
STRATEGIES = tuple(dict.fromkeys(STRATEGY_NAMES.values()))


def canonical_strategy(name):
    if not isinstance(name, str) or name not in STRATEGY_NAMES:
        raise ValueError(f"Unknown strategy {name!r}")
    return STRATEGY_NAMES[name]


TURN_REFERENCE = re.compile(r"\bS\d+-T\d+\b", re.ASCII)
ANSWER_END = re.compile(
    r"(?:[\[【（(]\s*S\d+-T\d+(?:[\s,，、;；]+S\d+-T\d+)*\s*[\]】）)]"
    r"[\s,，、;；。.!！?？]*)+$"
)
MODES = (
    "invalid_citation",
    "false_abstention",
    "missed_abstention",
    "stale_fact_recall",
    "cross_lingual_entity_mismatch",
    "misattribution",
    "pragmatic_drift",
    "other_incorrect",
    "missing_evidence_grounding",
)


def mcnemar(wins: int, losses: int):
    """Two-sided exact binomial test on the two discordant cells."""
    if min(wins, losses) < 0:
        raise ValueError("Discordance counts cannot be negative")
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def paired_stats(left, right):
    """Effect is right minus left. No overlap means no estimate or test."""
    keys = sorted(left.keys() & right.keys())
    a, b = ([int(group[k].accurate) for k in keys] for group in (left, right))
    both = sum(x * y for x, y in zip(a, b))
    wins, losses = sum(b) - both, sum(a) - both
    n = len(keys)
    ci = metrics.paired_bootstrap_diff(a, b) if n else {}
    return {
        "n": n,
        "left_accuracy": round(sum(a) / n, 4) if n else None,
        "right_accuracy": round(sum(b) / n, 4) if n else None,
        "delta": ci.get("observed_diff"),
        "ci_low": ci.get("ci_95_low"),
        "ci_high": ci.get("ci_95_high"),
        "p_exact": mcnemar(wins, losses) if n else None,
        "both_correct": both,
        "right_only": wins,
        "left_only": losses,
        "both_wrong": n - both - wins - losses,
    }


def _structured_ids(records):
    ids = set()
    for record in records:
        if isinstance(record, dict):
            for key in ("evidence_turns", "evidence_turn"):
                values = record.get(key, [])
                for value in values if isinstance(values, list) else [values]:
                    if isinstance(value, str):
                        ids.update(TURN_REFERENCE.findall(value))
    return ids


def evidence(sample, pred, strategy):
    """Distinguish answer-end citations, ledger extraction and explicit metadata."""
    answer = pred["prediction"]
    mentioned = set(TURN_REFERENCE.findall(answer))
    tail = ANSWER_END.search(answer)
    cited = set(TURN_REFERENCE.findall(tail.group())) if tail else set()
    explicit = _structured_ids([pred])
    ledger = pred.get("extracted_memory")
    if isinstance(ledger, str):
        try:
            ledger = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", ledger.strip()))
        except ValueError:
            ledger = None
    extracted = _structured_ids(ledger if isinstance(ledger, list) else [])
    valid = {t["turn_id"] for s in sample["sessions"] for t in s["turns"]}
    required = set(sample["gold_answer"]["required_evidence_turns"])
    if strategy == "S3":
        checked = cited
    elif strategy == "S2":
        checked = extracted | explicit
    elif mentioned or "evidence_turns" in pred or "evidence_turn" in pred:
        checked = mentioned | explicit
    else:
        checked = None

    def coverage(ids):
        return round(len(ids & required) / len(required), 4)

    return {
        "cited_evidence": sorted(checked) if checked is not None else None,
        "missing_evidence": sorted(required - checked) if checked is not None else None,
        "ledger_evidence": sorted(extracted),
        "answer_citations": sorted(cited),
        "ledger_evidence_coverage": coverage(extracted)
        if strategy in ("S2", "S3") or extracted
        else None,
        "answer_citation_coverage": coverage(cited) if strategy == "S3" or mentioned else None,
        "invalid_citation_ids": sorted((mentioned | explicit | extracted) - valid),
    }


def grounding_summary(items):
    result = {}
    for key in ("ledger_evidence_coverage", "answer_citation_coverage"):
        rates = [item[key] for item in items if item[key] is not None]
        result[key] = round(sum(rates) / len(rates), 4) if rates else None
    result["invalid_citation_ids"] = sorted(
        {tid for item in items for tid in item["invalid_citation_ids"]}
    )
    return result


def item_detail(sample, pred, score, strategy):
    modes = []
    gold = sample["gold_answer"]
    if not score.accurate:
        if gold["should_abstain"]:
            modes.append("missed_abstention")
        elif (
            metrics.asserted_phrases(pred["prediction"], metrics.ABSTENTION_MARKERS)
            and not score.fact_recalled
        ):
            modes.append("false_abstention")
        if score.stale_memory:
            modes.append("stale_fact_recall")
        if score.misattributed:
            modes.append(
                "cross_lingual_entity_mismatch"
                if LANGUAGE[score.language_track] == "ZH-JA"
                else "misattribution"
            )
        if score.pragmatic_drift:
            modes.append("pragmatic_drift")
        if not modes:
            modes.append("other_incorrect")
    grounding = evidence(sample, pred, strategy)
    if grounding["invalid_citation_ids"]:
        modes.append("invalid_citation")
    if grounding["missing_evidence"]:
        modes.append("missing_evidence_grounding")
    return dict(
        model=pred["model"],
        strategy=strategy,
        **asdict(score),
        failure_modes=modes,
        query=sample["query"]["text"],
        prediction=pred["prediction"],
        primary_answer=gold["primary_answer"],
        required_evidence=gold["required_evidence_turns"],
        **grounding,
    )


def prediction_rows(paths):
    """Read runner JSONL, folders, or JSON manifests with paths relative to the manifest."""
    for path in map(Path, paths):
        if path.is_dir():
            files = sorted(path.rglob("*.jsonl"))
            if not files:
                raise ValueError(f"No prediction JSONL in {path}")
            yield from prediction_rows(files)
        elif path.suffix.lower() == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            runs = obj.get("runs") if isinstance(obj, dict) else obj
            if not isinstance(runs, list) or not runs:
                raise ValueError(f"{path}: expected a nonempty runs array")
            for run in runs:
                spec = {"path": run} if isinstance(run, str) else run
                if type(spec) is not dict or type(spec.get("path")) is not str:
                    raise ValueError(f"{path}: each run needs a JSONL path")
                if "strategy" in spec:
                    spec["strategy"] = canonical_strategy(spec["strategy"])
                for row in load_jsonl(path.parent / spec["path"]):
                    if "strategy" in row:
                        row["strategy"] = canonical_strategy(row["strategy"])
                    for field in ("model", "strategy"):
                        if field in spec and row.get(field, spec[field]) != spec[field]:
                            raise ValueError(f"{path}: conflicting {field} in manifest")
                        if field in spec:
                            row[field] = spec[field]
                    yield row
        else:
            yield from load_jsonl(path)


def run_slices(group):
    """Yield track contrasts overall, by dimension, by language and at their intersections."""
    slices = defaultdict(lambda: {"track_a": {}, "track_b": {}})
    for score in group.values():
        for d in ("All", score.dimension):
            for lang in ("All", LANGUAGE[score.language_track]):
                slices[d, lang][score.data_track][score.pair_id] = score
    for (d, lang), tracks in sorted(slices.items()):
        yield dict(dimension=d, language=lang, **paired_stats(tracks["track_a"], tracks["track_b"]))


def analyze(track_b, track_a, predictions, demo=False):
    validation = validate_matched_tracks(track_b, track_a)
    if not validation.ok:
        raise ValueError("\n".join(validation.errors))
    samples = {s["sample_id"]: s for s in track_b + track_a}
    runs = defaultdict(dict)
    details = []
    by_run = defaultdict(list)
    for row in predictions:
        if (MOCK in json.dumps(row, ensure_ascii=False)) != demo:
            raise ValueError(
                "Keep MOCK_PIPELINE_VERIFICATION separate. Use --demo-mock for verification."
            )
        sid = row.get("sample_id")
        if not isinstance(sid, str) or sid not in samples:
            raise ValueError(f"Unknown sample_id {sid}")
        s = samples[sid]
        if any(row.get(key, s[key]) != s[key] for key in ("pair_id", "data_track")):
            raise ValueError(f"Prediction metadata mismatch for {sid}")
        model = row.get("model")
        strategy = canonical_strategy(row.get("strategy"))
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"{sid}: model and S0–S3 strategy required")
        if type(row.get("prediction")) is not str:
            raise ValueError(f"{sid}: expected prediction string")
        run = runs[model, strategy]
        if sid in run:
            raise ValueError(f"Duplicate prediction for {model} / {strategy} / {sid}")
        run[sid] = score = metrics.score_prediction(s, row["prediction"])
        detail = item_detail(s, row, score, strategy)
        details.append(detail)
        by_run[model, strategy].append(detail)
    if not details:
        raise ValueError("No predictions supplied")
    details.sort(key=lambda r: (r["model"], r["strategy"], r["sample_id"]))
    counts = Counter(
        (x["model"], x["strategy"], mode) for x in details for mode in x["failure_modes"]
    )
    noise, ablations, groups, breakdown, errors = [], [], [], [], []
    for (model, strategy), group in sorted(runs.items()):
        key = {"model": model, "strategy": strategy}
        scores = list(group.values())
        contrasts = list(run_slices(group))
        groups.append(
            dict(
                **key,
                **metrics.summarize_scores(scores, samples),
                **grounding_summary(by_run[model, strategy]),
                coverage=round(len(scores) / len(samples), 4),
            )
        )
        noise.extend(dict(**key, **v) for v in contrasts)
        cells = defaultdict(list)
        for score in scores:
            cells[score.dimension, score.language_track].append(score)
        for (dimension, language), items in sorted(cells.items()):
            breakdown.append(
                dict(
                    **key,
                    dimension=dimension,
                    language_track=language,
                    language=LANGUAGE[language],
                    **metrics.summarize_scores(items, samples),
                )
            )
        for mode in MODES:
            errors.append(dict(**key, failure_mode=mode, count=counts[model, strategy, mode]))
        if strategy != "S0":
            # Avoid treating the two versions of a scenario as independent observations.
            for track in ("track_b", "track_a"):
                baseline = runs.get((model, "S0"), {})
                target = {k: v for k, v in group.items() if v.data_track == track}
                ablations.append(
                    dict(**key, baseline="S0", data_track=track, **paired_stats(baseline, target))
                )
    pooled = metrics.summarize_runs(runs, samples)
    pooled.update(grounding_summary(details))
    return {
        "mode": MOCK if demo else "EVALUATION",
        "dataset_items": len(samples),
        "warnings": validation.warnings,
        "overall": pooled,
        "runs": groups,
        "noise": noise,
        "ablations": ablations,
        "breakdown": breakdown,
        "attribution": errors,
        "items": details,
    }


def demo_predictions(samples):
    """MOCK_PIPELINE_VERIFICATION only. Reuse gold answers and traps, never generate samples."""
    for model in ("Fixture A", "Fixture B"):
        for i, strategy in enumerate(STRATEGIES):
            for j, sample in enumerate(samples):
                gold = sample["gold_answer"]
                traps = [p for phrases in gold["forbidden_errors"].values() for p in phrases]
                hit = (j + (model == "Fixture B") + 2 * (i == 1)) % 4 < (2, 1, 3, 4)[i]
                prediction = (
                    gold["primary_answer"]
                    if hit
                    else (traps[0] if traps and i != 1 else metrics.ABSTENTION_MARKERS[0])
                )
                if strategy == "S3":
                    prediction += " " + " ".join(
                        f"[{tid}]" for tid in gold["required_evidence_turns"]
                    )
                yield dict(
                    mode=MOCK,
                    model=model,
                    strategy=strategy,
                    sample_id=sample["sample_id"],
                    prediction=prediction,
                    **(
                        {"extracted_memory": [{"evidence_turns": gold["required_evidence_turns"]}]}
                        if strategy == "S3"
                        else {}
                    ),
                )


def generate(args):
    from .report_views import publish

    if args.demo_mock:
        if (
            args.track_a
            or args.track_b
            or args.predictions
            or (args.out_dir and Path(args.out_dir).resolve() != DEMO_DIR.resolve())
        ):
            raise ValueError("--demo-mock only uses data/exemplars and outputs/demo_report")
        b, a = (load_jsonl(EXEMPLARS / f"track_{t}_exemplars.jsonl") for t in ("b", "a"))
        report = analyze(b, a, demo_predictions(b + a), demo=True)
        out = DEMO_DIR
    else:
        if not all((args.track_a, args.track_b, args.predictions, args.out_dir)):
            raise ValueError("Require --track-b, --track-a, --predictions and --out-dir")
        out = Path(args.out_dir)
        if out.resolve().is_relative_to(DEMO_DIR.resolve()):
            raise ValueError("outputs/demo_report is reserved for mock verification")
        report = analyze(
            load_jsonl(Path(args.track_b)),
            load_jsonl(Path(args.track_a)),
            prediction_rows(args.predictions),
        )
    files = publish(report, out)
    print(report["mode"], *files, sep="\n")
    return 0
