"""Zero-dependency OpenAI-compatible batch evaluation runner (with resume support).

Works seamlessly with:
- Volcengine Ark (Doubao)   --base-url https://ark.cn-beijing.volces.com/api/v3
- Aliyun DashScope (Qwen)   --base-url https://dashscope.aliyuncs.com/compatible-mode/v1
- DeepSeek Official API     --base-url https://api.deepseek.com/v1
- ModelScope / SiliconFlow / OpenRouter
"""

from __future__ import annotations

import json
import os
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
) -> dict[str, Any]:
    """Call any OpenAI-compatible /chat/completions endpoint via stdlib urllib."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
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
                content = body["choices"][0]["message"]["content"]
                usage = body.get("usage", {})
                return {"content": content, "usage": usage}
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, TimeoutError) as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"API call failed after {max_retries} retries: {last_err}")


def predict_sample(
    sample: dict[str, Any],
    strategy_name: str,
    strategy_cfg: dict[str, Any],
    model: str,
    chat: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Run the same history-only protocol with a local or remote chat backend."""
    mode = strategy_cfg["mode"]
    transcript = format_history_transcript(sample)
    q = sample["query"]
    query_block = f"当前日期：{q['timestamp']}\n用户当前问题：{q['text']}"

    extracted_memory: str | None = None
    extract_usage: dict[str, Any] = {}
    if mode == "two_stage":
        ext_resp = chat(
            system_prompt=strategy_cfg["extract_system_prompt"],
            user_prompt=f"以下是多轮历史对话：\n\n{transcript}",
            temperature=0.0,
            max_tokens=1200,
        )
        extracted_memory = ext_resp["content"]
        extract_usage = ext_resp["usage"]
        qa_user_prompt = f"以下是提取出的长期记忆：\n\n{extracted_memory}\n\n{query_block}"
    else:
        qa_user_prompt = f"以下是多轮历史对话：\n\n{transcript}\n\n{query_block}"

    qa_resp = chat(
        system_prompt=strategy_cfg["qa_system_prompt"],
        user_prompt=qa_user_prompt,
        temperature=0.0,
        max_tokens=600,
    )

    return {
        "sample_id": sample["sample_id"],
        "pair_id": sample["pair_id"],
        "data_track": sample["data_track"],
        "model": model,
        "strategy": strategy_name,
        "extracted_memory": extracted_memory,
        "prediction": qa_resp["content"],
        "extract_usage": extract_usage,
        "qa_usage": qa_resp["usage"],
    }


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
) -> Path:
    """Batch-run a prompt strategy with automatic checkpoint resume."""
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise OSError(f"Missing API key in environment variable '{api_key_env}'")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed: set[tuple[str, str, str]] = set()
    if output_jsonl.exists():
        with output_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    completed.add((row.get("model"), row.get("strategy"), row["sample_id"]))

    def chat(**kwargs: Any) -> dict[str, Any]:
        return call_openai_compatible_chat(
            base_url=base_url, api_key=api_key, model=model, **kwargs
        )

    with output_jsonl.open("a", encoding="utf-8") as out_fh:
        for sample in samples:
            sid = sample["sample_id"]
            key = (model, strategy_name, sid)
            if key in completed:
                continue

            record = predict_sample(sample, strategy_name, strategy_cfg, model, chat)
            out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_fh.flush()
            completed.add(key)
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    return output_jsonl
