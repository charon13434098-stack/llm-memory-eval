"""Zero-dependency OpenAI-compatible batch evaluation runner (with resume support).

Works seamlessly with:
- Volcengine Ark (Doubao)   --base-url https://ark.cn-beijing.volces.com/api/v3
- Aliyun DashScope (Qwen)   --base-url https://dashscope.aliyuncs.com/compatible-mode/v1
- DeepSeek Official API     --base-url https://api.deepseek.com/v1
- ModelScope / SiliconFlow / OpenRouter
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any


def format_history_transcript(sample: dict[str, Any]) -> str:
    """Render multi-session dialogue into a clean timestamped transcript with turn IDs."""
    lines: list[str] = []
    for sess in sample["sessions"]:
        lines.append(f"=== Session {sess['session_id']} ({sess['timestamp']}) ===")
        for turn in sess["turns"]:
            role_label = "User" if turn["role"] == "user" else "Assistant"
            lines.append(f"[{turn['turn_id']}] {role_label}: {turn['text']}")
        lines.append("")
    return "\n".join(lines).strip()


RUNNER_PROTOCOL_VERSION = "v2"


def call_openai_compatible_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 800,
    timeout: int = 60,
    max_retries: int = 3,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call any OpenAI-compatible /chat/completions endpoint via stdlib urllib."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if extra_body:
        payload.update(extra_body)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choice = body["choices"][0]
                content = choice["message"].get("content")
                finish_reason = choice.get("finish_reason")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(
                        f"Empty completion content (finish_reason={finish_reason!r})"
                    )
                usage = dict(body.get("usage", {}) or {})
                if finish_reason is not None:
                    usage["finish_reason"] = finish_reason
                return {
                    "content": content,
                    "usage": usage,
                    "finish_reason": finish_reason,
                    "response_model": body.get("model"),
                }
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            KeyError,
            IndexError,
            TimeoutError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"API call failed after {max_retries} retries: {last_err}")


def compute_run_fingerprint(
    sample: dict[str, Any],
    strategy_name: str,
    strategy_cfg: dict[str, Any],
    model: str,
    *,
    base_url: str = "",
    decoding_params: dict[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 fingerprint over protocol, endpoint, decoding, prompt, and sample."""
    payload = {
        "protocol_version": RUNNER_PROTOCOL_VERSION,
        "base_url": base_url.rstrip("/"),
        "model": model,
        "strategy": strategy_name,
        "strategy_cfg": strategy_cfg,
        "decoding_params": decoding_params or {},
        "sample_id": sample["sample_id"],
        "pair_id": sample["pair_id"],
        "data_track": sample["data_track"],
        "transcript": format_history_transcript(sample),
        "query": {
            "timestamp": sample["query"]["timestamp"],
            "text": sample["query"]["text"],
        },
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def predict_sample(
    sample: dict[str, Any],
    strategy_name: str,
    strategy_cfg: dict[str, Any],
    model: str,
    chat: Callable[..., dict[str, Any]],
    *,
    base_url: str = "",
    temperature: float = 0.0,
    extract_max_tokens: int = 1200,
    qa_max_tokens: int = 600,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the same history-only protocol with a local or remote chat backend."""
    mode = strategy_cfg["mode"]
    transcript = format_history_transcript(sample)
    q = sample["query"]
    query_block = f"当前日期：{q['timestamp']}\n用户当前问题：{q['text']}"
    decoding_params: dict[str, Any] = {
        "temperature": temperature,
        "extract_max_tokens": extract_max_tokens if mode == "two_stage" else None,
        "qa_max_tokens": qa_max_tokens,
        "extra_body": extra_body or None,
    }
    extra_kw = {"extra_body": extra_body} if extra_body is not None else {}

    extracted_memory: str | None = None
    extract_usage: dict[str, Any] = {}
    provider_model: str | None = None
    if mode == "two_stage":
        ext_resp = chat(
            system_prompt=strategy_cfg["extract_system_prompt"],
            user_prompt=f"以下是多轮历史对话：\n\n{transcript}",
            temperature=temperature,
            max_tokens=extract_max_tokens,
            **extra_kw,
        )
        extracted_memory = ext_resp.get("content")
        if not isinstance(extracted_memory, str) or not extracted_memory.strip():
            raise RuntimeError(
                f"Empty extracted_memory for {sample['sample_id']} ({strategy_name})"
            )
        extract_usage = dict(ext_resp.get("usage", {}) or {})
        if "finish_reason" in ext_resp and "finish_reason" not in extract_usage:
            extract_usage["finish_reason"] = ext_resp["finish_reason"]
        provider_model = ext_resp.get("response_model") or provider_model
        qa_user_prompt = f"以下是提取出的长期记忆：\n\n{extracted_memory}\n\n{query_block}"
    else:
        qa_user_prompt = f"以下是多轮历史对话：\n\n{transcript}\n\n{query_block}"

    qa_resp = chat(
        system_prompt=strategy_cfg["qa_system_prompt"],
        user_prompt=qa_user_prompt,
        temperature=temperature,
        max_tokens=qa_max_tokens,
        **extra_kw,
    )
    prediction = qa_resp.get("content")
    if not isinstance(prediction, str) or not prediction.strip():
        raise RuntimeError(f"Empty prediction for {sample['sample_id']} ({strategy_name})")
    qa_usage = dict(qa_resp.get("usage", {}) or {})
    if "finish_reason" in qa_resp and "finish_reason" not in qa_usage:
        qa_usage["finish_reason"] = qa_resp["finish_reason"]
    provider_model = qa_resp.get("response_model") or provider_model

    return {
        "sample_id": sample["sample_id"],
        "pair_id": sample["pair_id"],
        "data_track": sample["data_track"],
        "model": model,
        "provider_model": provider_model,
        "base_url": base_url.rstrip("/"),
        "strategy": strategy_name,
        "protocol_version": RUNNER_PROTOCOL_VERSION,
        "decoding_params": decoding_params,
        "run_fingerprint": compute_run_fingerprint(
            sample,
            strategy_name,
            strategy_cfg,
            model,
            base_url=base_url,
            decoding_params=decoding_params,
        ),
        "extracted_memory": extracted_memory,
        "prediction": prediction,
        "extract_usage": extract_usage,
        "qa_usage": qa_usage,
    }


def _rewrite_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically replace *path* with serialized *rows*."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _is_valid_cached_row(row: dict[str, Any], mode: str) -> bool:
    """Ensure a cached row contains non-empty prediction (and extracted memory for two_stage)."""
    pred = row.get("prediction")
    if not isinstance(pred, str) or not pred.strip():
        return False
    if mode == "two_stage":
        mem = row.get("extracted_memory")
        if not isinstance(mem, str) or not mem.strip():
            return False
    return True


def run_strategy_on_dataset(
    *,
    samples: list[dict[str, Any]],
    strategy_name: str,
    strategy_cfg: dict[str, Any],
    base_url: str,
    model: str,
    output_jsonl: Path,
    api_key_env: str = "OPENAI_API_KEY",
    sleep_seconds: float = 0.5,
    temperature: float = 0.0,
    extract_max_tokens: int = 1200,
    qa_max_tokens: int = 600,
    extra_body: dict[str, Any] | None = None,
) -> Path:
    """Batch-run a prompt strategy with fingerprint-validated checkpoint resume."""
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise OSError(f"Missing API key in environment variable '{api_key_env}'")

    mode = strategy_cfg["mode"]
    decoding_params: dict[str, Any] = {
        "temperature": temperature,
        "extract_max_tokens": extract_max_tokens if mode == "two_stage" else None,
        "qa_max_tokens": qa_max_tokens,
        "extra_body": extra_body or None,
    }

    expected_fps: dict[tuple[str, str, str], str] = {}
    for sample in samples:
        key3 = (model, strategy_name, sample["sample_id"])
        fp = compute_run_fingerprint(
            sample,
            strategy_name,
            strategy_cfg,
            model,
            base_url=base_url,
            decoding_params=decoding_params,
        )
        if key3 in expected_fps and expected_fps[key3] != fp:
            raise ValueError(
                f"Conflicting inputs for duplicate sample_id '{sample['sample_id']}' in same batch"
            )
        expected_fps[key3] = fp

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed: set[tuple[str, str, str, str]] = set()
    if output_jsonl.exists():
        kept_rows: list[dict[str, Any]] = []
        pruned_stale = False
        with output_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    pruned_stale = True
                    continue
                if not isinstance(row, dict) or "sample_id" not in row:
                    pruned_stale = True
                    continue
                row_key = (row.get("model"), row.get("strategy"), row["sample_id"])
                row_fp = row.get("run_fingerprint")
                if row_key in expected_fps:
                    if (
                        row_fp == expected_fps[row_key]
                        and _is_valid_cached_row(row, mode)
                        and (*row_key, row_fp) not in completed
                    ):
                        completed.add((*row_key, row_fp))
                        kept_rows.append(row)
                    else:
                        pruned_stale = True
                else:
                    kept_rows.append(row)
        if pruned_stale:
            _rewrite_jsonl_atomic(output_jsonl, kept_rows)

    def chat(**kwargs: Any) -> dict[str, Any]:
        return call_openai_compatible_chat(
            base_url=base_url, api_key=api_key, model=model, **kwargs
        )

    with output_jsonl.open("a", encoding="utf-8") as out_fh:
        for sample in samples:
            sid = sample["sample_id"]
            fp = expected_fps[(model, strategy_name, sid)]
            key = (model, strategy_name, sid, fp)
            if key in completed:
                continue

            record = predict_sample(
                sample,
                strategy_name,
                strategy_cfg,
                model,
                chat,
                base_url=base_url,
                temperature=temperature,
                extract_max_tokens=extract_max_tokens,
                qa_max_tokens=qa_max_tokens,
                extra_body=extra_body,
            )
            out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_fh.flush()
            completed.add(key)
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    return output_jsonl
