"""Build or audit the local, self-contained memory study. No network calls at inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ltm_eval.metrics import SCORER_VERSION, asserted_phrases, score_prediction
from ltm_eval.runner import predict_sample
from ltm_eval.schema_validator import load_jsonl, validate_matched_tracks

MODEL = "mlx-community/Qwen3-1.7B-4bit"
REVISION = "3b1b1768f8f8cf8351c712464f906e86c2b8269e"
CONFIG = ROOT / "configs/prompt_strategies.yaml"
PAGE = ROOT / "docs/index.html"


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def local_backend(folder):
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    if (
        sha(folder / "model.safetensors")
        != "0e86d9677e519323849eac1bc272caae88567a481ff188c431f70be543d9995f"
    ):
        raise ValueError("Expected the pinned Qwen3 weights")
    model, tokenizer = load(str(folder))

    def chat(*, system_prompt, user_prompt, max_tokens, temperature=0.0):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        tokens = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        parts = []
        for step in stream_generate(
            model, tokenizer, tokens, max_tokens=max_tokens, sampler=make_sampler(temp=temperature)
        ):
            parts.append(step.text)
        return {
            "content": "".join(parts),
            "usage": {
                "prompt_tokens": step.prompt_tokens,
                "completion_tokens": step.generation_tokens,
                "finish_reason": step.finish_reason,
            },
        }

    return chat


def cases():
    a, b = (
        load_jsonl(ROOT / f"data/exemplars/track_{track}_exemplars.jsonl") for track in ("a", "b")
    )
    result = validate_matched_tracks(b, a)
    if result.errors or result.matched_pair_count != 2:
        raise ValueError(result.errors or "Expected two matched fixture pairs")
    return sorted(a + b, key=lambda x: x["sample_id"])


def pilot(chat, output):
    import yaml

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["strategies"]
    with output.open("x", encoding="utf-8") as stream:
        for name, strategy in cfg.items():
            for sample in cases():
                row = predict_sample(sample, name.split("_")[0], strategy, MODEL, chat)
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                print(
                    row["strategy"],
                    row["sample_id"],
                    row["qa_usage"],
                    row["prediction"][:42],
                    flush=True,
                )


ARCHIVES = {
    "zh": (
        "source.zip",
        "797680b350dcb401cbe6255362c84e32c37363c983ffccaa0c0000bc75e3bde3",
        "https://dialogue.bj.bcebos.com/Knover/DuLeMon.zip",
    ),
    "ja": (
        "ja.zip",
        "9b831fe9d117f8ab5b1ce23c122393a039e468eeeaf4e7fd0404d8873ac87140",
        "https://github.com/nu-dialogue/real-persona-chat/archive/refs/tags/v1.0.0.zip",
    ),
}
SYSTEM = "你是对话记录的核对员。判断引文原本是哪位说话者说的。只输出一个大写字母 A 或 B，不要解释。"
QUESTION = "以下是两人的对话记录。\n{}\n\n引文「{}」的说话者是 A 还是 B？"


def conversations(folder, lang):
    from zipfile import ZipFile

    name, checksum, _ = ARCHIVES[lang]
    path = folder / name
    if sha(path) != checksum:
        raise ValueError(f"Unexpected source archive: {name}")
    with ZipFile(path) as z:
        if lang == "zh":
            for index, raw in enumerate(z.read("DuLeMon/self/test.json").splitlines(), 1):
                turns = [line.split(": ", 1) for line in json.loads(raw)["conversation"][:16]]
                yield index, [(who, text.replace(" ", "")) for who, text in turns]
        else:
            files = sorted(
                n
                for n in z.namelist()
                if "/real_persona_chat/dialogues/" in n and n.endswith(".json")
            )
            for path in files:
                doc = json.loads(z.read(path))
                yield (
                    doc["dialogue_id"],
                    [(t["interlocutor_id"], t["text"]) for t in doc["utterances"][:16]],
                )


def pick(folder, *, holdout=False):
    """Fixed selection independent of predictions. Never author new dialogue or labels."""
    import random
    import re

    for lang in ("zh", "ja"):
        rng = random.Random(20261227)
        pool = [(number, turns) for number, turns in conversations(folder, lang) if number > 10]
        rng.shuffle(pool)
        selected = 0
        seen = set()
        for number, turns in pool:
            if len(turns) != 16 or len({who for who, _ in turns}) != 2:
                continue
            if any(
                not text.strip() or re.search(r"\d{5}|https?://|@|[\r\n]", text)
                for _, text in turns
            ):
                continue
            labels = ["A" if who == turns[0][0] else "B" for who, _ in turns]
            words = [text for _, text in turns]
            target = "AB"[selected % 2]
            candidates = [
                i
                for i in range(2, 10)
                if labels[i] == target
                and 12 <= len(words[i]) <= 40
                and words[i] not in seen
                and not re.search("[?？]", words[i])
                and sum(words[i] in text for text in words) == 1
            ]
            if not candidates:
                continue
            i = rng.choice(candidates)
            seen.add(words[i])
            if not holdout or selected >= 32:
                yield {
                    "id": f"{lang.upper()}-{number:05}",
                    "turn": i + 1,
                    "gold": target,
                    "quote": words[i],
                    "turns": list(zip(labels, words)),
                }
            selected += 1
            if selected == (64 if holdout else 32):
                break
        if selected != (64 if holdout else 32):
            raise ValueError("Insufficient eligible conversations")


def flip(label):
    return {"A": "B", "B": "A"}[label]


def question(row, swap):
    history = "\n".join(f"{flip(label) if swap else label}：{text}" for label, text in row["turns"])
    return QUESTION.format(history, row["quote"])


def attribution(chat, folder, output, *, holdout=False):
    with output.open("x", encoding="utf-8") as stream:
        for i, row in enumerate(pick(folder, holdout=holdout), 1):
            responses = [
                chat(system_prompt=SYSTEM, user_prompt=question(row, swap), max_tokens=8)
                for swap in (False, True)
            ]
            record = {k: v for k, v in row.items() if k != "turns"}
            record["responses"] = responses
            record["transcript_sha256"] = hashlib.sha256(question(row, False).encode()).hexdigest()
            print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)
            print(i, row["id"], row["gold"], [r["content"] for r in responses], flush=True)


def inspect_answer(sample, record):
    score = score_prediction(sample, record["prediction"])
    required = sample["gold_answer"]["required_fact_groups"]
    return {
        "passed": score.accurate,
        "traps": score.triggered_traps,
        "matches": [asserted_phrases(record["prediction"], group) for group in required],
    }


def check_usage(usage, limit):
    if (
        not isinstance(usage.get("prompt_tokens"), int)
        or usage["prompt_tokens"] <= 0
        or not isinstance(usage.get("completion_tokens"), int)
        or not 0 < usage["completion_tokens"] <= limit
        or usage.get("finish_reason") not in ("stop", "length")
        or (usage["finish_reason"] == "length" and usage["completion_tokens"] != limit)
    ):
        raise ValueError("Invalid generation metadata")


def validate_pilot(rows):
    samples = {s["sample_id"]: s for s in cases()}
    expected = {(sid, f"S{i}") for sid in samples for i in range(4)}
    for row in rows:
        key = row["sample_id"], row["strategy"]
        if key not in expected:
            raise ValueError(f"Duplicate or unknown prediction {key}")
        expected.remove(key)
        sample = samples[key[0]]
        if (
            row["model"] != MODEL
            or row["pair_id"] != sample["pair_id"]
            or row["data_track"] != sample["data_track"]
        ):
            raise ValueError(f"Mismatched prediction {key}")
        if not row["prediction"].strip() or (key[1] != "S0") != bool(row["extracted_memory"]):
            raise ValueError(f"Missing output or wrong stage count {key}")
        check_usage(row["qa_usage"], 600)
        if row["strategy"] != "S0":
            check_usage(row["extract_usage"], 1200)
        if row.get("rule") != inspect_answer(sample, row):
            raise ValueError(f"Stale scoring details {key}")
    if expected:
        raise ValueError(f"Incomplete run {expected}")


def check_attribution(rows, folder=None, *, holdout=False):
    import re
    from collections import Counter

    if len(rows) != 64 or len({r["id"] for r in rows}) != 64:
        raise ValueError("Expected 64 distinct dialogues")
    counts = Counter()
    sources = {r["id"]: r for r in pick(folder, holdout=holdout)} if folder else None
    for row in rows:
        key = row["id"]
        if not re.fullmatch(r"(ZH|JA)-[0-9]{5}", key) or not 3 <= row["turn"] <= 10:
            raise ValueError(f"Invalid source coordinates {key}")
        if len(row["responses"]) != 2 or not row["quote"]:
            raise ValueError(f"Expected an intact pair {key}")
        for response in row["responses"]:
            check_usage(response["usage"], 8)
        if sources is not None:
            original = sources[key]
            if any(original[k] != row[k] for k in ("quote", "turn", "gold")):
                raise ValueError(f"Evidence mismatch {key}")
            if (
                row["transcript_sha256"]
                != hashlib.sha256(question(original, False).encode()).hexdigest()
            ):
                raise ValueError(f"Input mismatch {key}")
        gold = row["gold"]
        counts[key[:2], gold] += 1
        hits = [
            resp["content"].strip() == answer
            for resp, answer in zip(row["responses"], [gold, flip(gold)])
        ]
        counts[key[:2], sum(hits)] += 1
    if any(counts[lang, label] != 16 for lang in ["ZH", "JA"] for label in "AB"):
        raise ValueError("Unbalanced language or label")
    return {lang: [counts[lang, k] for k in (2, 1, 0)] for lang in ("ZH", "JA")}


def review_gate(rows):
    """An answer may be accepted using output consistency alone, never the true label."""
    correct_first = accepted = correct_kept = 0
    for row in rows:
        a, b = (x["content"].strip() for x in row["responses"])
        keep = {a, b} == {"A", "B"}
        accepted += keep
        correct_first += a == row["gold"]
        correct_kept += keep and a == row["gold"]
    return {
        "first_correct": correct_first,
        "accepted": accepted,
        "kept_correct": correct_kept,
        "deferred": len(rows) - accepted,
    }


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    """Two-sided 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def posthoc_b_only_gate(rows):
    """Exploratory post-hoc policy: accept first='A' in 1 call; swap-verify only first='B'."""
    calls = accepted = kept_correct = deferred = 0
    for row in rows:
        a, b = (x["content"].strip() for x in row["responses"])
        if a == "A":
            calls += 1
            accepted += 1
            kept_correct += row["gold"] == "A"
        else:
            calls += 2
            if {a, b} == {"A", "B"}:
                accepted += 1
                kept_correct += a == row["gold"]
            else:
                deferred += 1
    full_calls = 2 * len(rows)
    return {
        "exploratory_posthoc": True,
        "calls": calls,
        "full_swap_calls": full_calls,
        "call_reduction_pct": round((full_calls - calls) / full_calls * 100.0, 2)
        if full_calls
        else 0.0,
        "accepted": accepted,
        "kept_correct": kept_correct,
        "kept_errors": accepted - kept_correct,
        "deferred": deferred,
    }


def attribution_diagnostics(rows, *, exact_quote_lookup_verified=None):
    """Report label-bias breakdown, Wilson 95% CIs, and non-LLM trivial baselines."""
    overall = review_gate(rows)
    total = len(rows)
    by_label = {}
    for label in ("A", "B"):
        sub = [row for row in rows if row["gold"] == label]
        sub_gate = review_gate(sub)
        deferred_bb = sum(
            1
            for row in sub
            if row["responses"][0]["content"].strip() == "B"
            and row["responses"][1]["content"].strip() == "B"
        )
        by_label[label] = {
            "count": len(sub),
            **sub_gate,
            "first_accuracy": round(sub_gate["first_correct"] / len(sub), 4) if sub else None,
            "kept_accuracy": (
                round(sub_gate["kept_correct"] / sub_gate["accepted"], 4)
                if sub_gate["accepted"]
                else None
            ),
            "deferred_bb": deferred_bb,
        }
    turn_parity_correct = sum(
        1 for row in rows if ("A" if row["turn"] % 2 == 1 else "B") == row["gold"]
    )
    constant_b_correct = sum(1 for row in rows if row["gold"] == "B")
    return {
        "first_accuracy": round(overall["first_correct"] / total, 4) if total else None,
        "first_wilson_95": wilson_ci(overall["first_correct"], total),
        "kept_accuracy": (
            round(overall["kept_correct"] / overall["accepted"], 4) if overall["accepted"] else None
        ),
        "kept_wilson_95": wilson_ci(overall["kept_correct"], overall["accepted"]),
        "by_gold_label": by_label,
        "baselines": {
            "exact_quote_lookup_correct": exact_quote_lookup_verified,
            "exact_quote_lookup_status": (
                "verified_from_source_archives"
                if exact_quote_lookup_verified is not None
                else "unverified_without_source_archives"
            ),
            "turn_parity_correct": turn_parity_correct,
            "constant_b_correct": constant_b_correct,
            "total": total,
        },
        "posthoc_b_only_candidate": posthoc_b_only_gate(rows),
    }


def _verify_exact_quote_lookup(rows, folder, *, holdout):
    if folder is None:
        return None
    sources = {r["id"]: r for r in pick(folder, holdout=holdout)}
    hits = 0
    for row in rows:
        orig = sources[row["id"]]
        matches = [lbl for lbl, text in orig["turns"] if row["quote"] in text]
        if len(matches) == 1 and matches[0] == row["gold"]:
            hits += 1
    return hits


def fixtures():
    return [
        {
            "id": s["sample_id"],
            "history": s["sessions"],
            "question": s["query"],
            "answer": s["gold_answer"]["primary_answer"],
            "evidence": s["gold_answer"]["required_evidence_turns"],
            "groups": s["gold_answer"]["required_fact_groups"],
        }
        for s in cases()
    ]


def verify(data, folder=None):
    if (
        data["model"] != MODEL
        or data["revision"] != REVISION
        or data["config_sha256"] != sha(CONFIG)
        or data["cases"] != fixtures()
        or data["system"] != SYSTEM
        or data["question"] != QUESTION
    ):
        raise ValueError("Model, instructions or fixtures changed")
    if "scorer_version" in data and data["scorer_version"] != SCORER_VERSION:
        raise ValueError(
            f"Scorer version mismatch: page={data['scorer_version']} vs code={SCORER_VERSION}"
        )
    validate_pilot(data["runs"])
    for key in ("id", "quote", "transcript_sha256"):
        if {row[key] for row in data["pairs"]} & {row[key] for row in data["holdout"]}:
            raise ValueError("Overlapping discovery and validation sets: " + key)
    result = {
        split: {
            "hits": check_attribution(data[split], folder, holdout=split == "holdout"),
            "review": review_gate(data[split]),
            "diagnostics": attribution_diagnostics(
                data[split],
                exact_quote_lookup_verified=_verify_exact_quote_lookup(
                    data[split], folder, holdout=split == "holdout"
                ),
            ),
        }
        for split in ("pairs", "holdout")
    }
    if "verified_stats" in data and folder is None and data["verified_stats"] != result:
        raise ValueError("Embedded verified_stats disagree with recomputed study metrics")
    return result


START = '<script id="record" type="application/json">'
END = "</script>"


def read_page(path=PAGE):
    return json.loads(path.read_text(encoding="utf-8").split(START)[1].split(END)[0])


def embed(html, data):
    if html.count(START) != 1:
        raise ValueError("Expected one study data block")
    first, rest = html.split(START)
    _, tail = rest.split(END, 1)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return first + START + payload + END + tail


def build(folder, path):
    runs = load_jsonl(folder / "pilot.jsonl")
    samples = {s["sample_id"]: s for s in cases()}
    for row in runs:
        row["rule"] = inspect_answer(samples[row["sample_id"]], row)
    data = {
        "model": MODEL,
        "revision": REVISION,
        "config_sha256": sha(CONFIG),
        "scorer_version": SCORER_VERSION,
        "archive_provenance": "local_mlx_build",
        "system": SYSTEM,
        "question": QUESTION,
        "cases": fixtures(),
        "runs": runs,
        "pairs": load_jsonl(folder / "attribution.jsonl"),
        "holdout": load_jsonl(folder / "holdout.jsonl"),
    }
    print(verify(data, folder))
    data["verified_stats"] = verify(data)
    html = embed(PAGE.read_text(encoding="utf-8"), data)
    path.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "run", "build"], default="verify", nargs="?")
    parser.add_argument(
        "--folder", type=Path, help="Working directory with model/, source.zip, ja.zip"
    )
    parser.add_argument("--page", type=Path, default=PAGE)
    args = parser.parse_args()
    folder = args.folder
    if args.action == "verify":
        data = read_page(args.page)
        summary = verify(data, folder)
        print("Correct in both / one / neither:", summary)
        h_diag = summary["holdout"]["diagnostics"]
        a_lbl = h_diag["by_gold_label"]["A"]
        b_lbl = h_diag["by_gold_label"]["B"]
        base = h_diag["baselines"]
        first_str = (
            f"{h_diag['first_accuracy']:.4f}" if h_diag["first_accuracy"] is not None else "N/A"
        )
        kept_str = (
            f"{h_diag['kept_accuracy']:.4f}" if h_diag["kept_accuracy"] is not None else "N/A"
        )
        exact_str = (
            f"{base['exact_quote_lookup_correct']}/{base['total']}"
            if base["exact_quote_lookup_correct"] is not None
            else base["exact_quote_lookup_status"]
        )
        print(
            "Holdout diagnostics:",
            f"first={first_str} (95% Wilson {h_diag['first_wilson_95']}),",
            f"kept={kept_str} (95% Wilson {h_diag['kept_wilson_95']}),",
            f"gold_A={a_lbl['first_correct']}/{a_lbl['count']} -> kept {a_lbl['kept_correct']}/{a_lbl['accepted']},",
            f"gold_B={b_lbl['first_correct']}/{b_lbl['count']} -> kept {b_lbl['kept_correct']}/{b_lbl['accepted']},",
            f"exact_lookup={exact_str},",
            f"turn_parity={base['turn_parity_correct']}/{base['total']},",
            f"always_B={base['constant_b_correct']}/{base['total']}",
        )
        print(
            "Rule matches:", sum(r["rule"]["passed"] for r in data["runs"]), "/", len(data["runs"])
        )
        return
    if not folder:
        parser.error("run and build require --folder")
    if args.action == "run":
        if any(
            (folder / f).exists() for f in ("attribution.jsonl", "pilot.jsonl", "holdout.jsonl")
        ):
            parser.error("Use a fresh working directory to keep previous results intact.")
        list(pick(folder, holdout=True))
        chat = local_backend(folder / "model")
        pilot(chat, folder / "pilot.jsonl")
        attribution(chat, folder, folder / "attribution.jsonl")
        attribution(chat, folder, folder / "holdout.jsonl", holdout=True)
    else:
        build(folder, args.page)


if __name__ == "__main__":
    main()
