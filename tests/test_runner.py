from pathlib import Path

from ltm_eval import runner
from ltm_eval.schema_validator import load_jsonl


def test_resume_by_model_strategy_and_sample(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    sample = load_jsonl(root / "data/exemplars/track_b_exemplars.jsonl")[0]
    path = tmp_path / "checkpoint.jsonl"
    calls = []

    def fake(**kwargs):
        calls.append(kwargs["model"])
        return {"content": sample["gold_answer"]["primary_answer"], "usage": {}}

    monkeypatch.setenv("TEST_ONLY_KEY", "unused")
    monkeypatch.setattr(runner, "call_openai_compatible_chat", fake)
    for model, strategy in [("A", "S0"), ("A", "S0"), ("B", "S0"), ("B", "S1"), ("B", "S0")]:
        runner.run_strategy_on_dataset(
            samples=[sample, sample],
            strategy_name=strategy,
            strategy_cfg={"mode": "single_pass", "qa_system_prompt": ""},
            base_url="",
            model=model,
            output_jsonl=path,
            api_key_env="TEST_ONLY_KEY",
            sleep_seconds=0,
        )
    assert calls == ["A", "B", "B"]
    assert [(r["model"], r["strategy"]) for r in load_jsonl(path)] == [
        ("A", "S0"),
        ("B", "S0"),
        ("B", "S1"),
    ]


def test_resume_invalidates_stale_prompt_sample_and_legacy_rows(tmp_path, monkeypatch):
    import copy
    import json

    root = Path(__file__).resolve().parents[1]
    sample = load_jsonl(root / "data/exemplars/track_b_exemplars.jsonl")[0]
    path = tmp_path / "checkpoint.jsonl"
    responses = iter(["v1", "v2", "v3", "v4"])
    calls = []

    def fake(**kwargs):
        calls.append((kwargs["model"], kwargs["system_prompt"], kwargs["user_prompt"]))
        return {"content": next(responses), "usage": {}}

    monkeypatch.setenv("TEST_ONLY_KEY", "unused")
    monkeypatch.setattr(runner, "call_openai_compatible_chat", fake)

    # Seed another model's row plus a legacy row without run_fingerprint for A/S0
    other_row = {
        "sample_id": sample["sample_id"],
        "pair_id": sample["pair_id"],
        "data_track": sample["data_track"],
        "model": "OTHER",
        "strategy": "S0",
        "prediction": "keep-me",
    }
    legacy_row = {
        "sample_id": sample["sample_id"],
        "pair_id": sample["pair_id"],
        "data_track": sample["data_track"],
        "model": "A",
        "strategy": "S0",
        "prediction": "stale-legacy",
    }
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (other_row, legacy_row)) + "\n",
        encoding="utf-8",
    )

    cfg1 = {"mode": "single_pass", "qa_system_prompt": "prompt-v1"}
    # 1) Legacy row without fingerprint must be re-run and atomically replaced (no duplicates)
    runner.run_strategy_on_dataset(
        samples=[sample],
        strategy_name="S0",
        strategy_cfg=cfg1,
        base_url="",
        model="A",
        output_jsonl=path,
        api_key_env="TEST_ONLY_KEY",
        sleep_seconds=0,
    )
    rows = load_jsonl(path)
    assert len(calls) == 1
    assert len(rows) == 2
    assert {r["model"]: r["prediction"] for r in rows} == {"OTHER": "keep-me", "A": "v1"}

    # 2) Identical config and sample must hit cache
    runner.run_strategy_on_dataset(
        samples=[sample],
        strategy_name="S0",
        strategy_cfg=cfg1,
        base_url="",
        model="A",
        output_jsonl=path,
        api_key_env="TEST_ONLY_KEY",
        sleep_seconds=0,
    )
    assert len(calls) == 1

    # 3) Prompt change must bust cache and replace stale row cleanly
    cfg2 = {"mode": "single_pass", "qa_system_prompt": "prompt-v2"}
    runner.run_strategy_on_dataset(
        samples=[sample],
        strategy_name="S0",
        strategy_cfg=cfg2,
        base_url="",
        model="A",
        output_jsonl=path,
        api_key_env="TEST_ONLY_KEY",
        sleep_seconds=0,
    )
    rows = load_jsonl(path)
    assert len(calls) == 2
    assert len(rows) == 2
    assert {r["model"]: r["prediction"] for r in rows} == {"OTHER": "keep-me", "A": "v2"}

    # 4) Sample query edit must bust cache and replace stale row cleanly
    edited = copy.deepcopy(sample)
    edited["query"]["text"] = sample["query"]["text"] + "（补充说明）"
    runner.run_strategy_on_dataset(
        samples=[edited],
        strategy_name="S0",
        strategy_cfg=cfg2,
        base_url="",
        model="A",
        output_jsonl=path,
        api_key_env="TEST_ONLY_KEY",
        sleep_seconds=0,
    )
    rows = load_jsonl(path)
    assert len(calls) == 3
    assert len(rows) == 2
    assert {r["model"]: r["prediction"] for r in rows} == {"OTHER": "keep-me", "A": "v3"}

    # 5) Changing base_url or thinking-mode extra_body MUST bust cache
    runner.run_strategy_on_dataset(
        samples=[edited],
        strategy_name="S0",
        strategy_cfg=cfg2,
        base_url="https://api.example.com/v1",
        model="A",
        output_jsonl=path,
        api_key_env="TEST_ONLY_KEY",
        sleep_seconds=0,
        extra_body={"enable_thinking": False},
    )
    assert len(calls) == 4


def test_resume_handles_corrupt_jsonl_empty_prediction_and_conflicting_batch(
    tmp_path, monkeypatch
):
    import copy
    import json

    import pytest

    root = Path(__file__).resolve().parents[1]
    sample = load_jsonl(root / "data/exemplars/track_b_exemplars.jsonl")[0]
    path = tmp_path / "checkpoint.jsonl"
    cfg = {"mode": "single_pass", "qa_system_prompt": "p1"}

    # Seed corrupt trailing line + cached row with matching fingerprint but empty prediction
    fp = runner.compute_run_fingerprint(
        sample,
        "S0",
        cfg,
        "M1",
        base_url="https://ep.test/v1",
        decoding_params={
            "temperature": 0.0,
            "extract_max_tokens": None,
            "qa_max_tokens": 600,
            "extra_body": None,
        },
    )
    bad_cached = {
        "sample_id": sample["sample_id"],
        "model": "M1",
        "strategy": "S0",
        "run_fingerprint": fp,
        "prediction": "",
    }
    path.write_text(json.dumps(bad_cached) + "\n{truncated-json\n", encoding="utf-8")

    monkeypatch.setenv("TEST_ONLY_KEY", "unused")
    monkeypatch.setattr(
        runner,
        "call_openai_compatible_chat",
        lambda **kwargs: {
            "content": "fresh-ok",
            "usage": {"finish_reason": "stop"},
            "finish_reason": "stop",
            "response_model": "M1-2026",
        },
    )
    runner.run_strategy_on_dataset(
        samples=[sample],
        strategy_name="S0",
        strategy_cfg=cfg,
        base_url="https://ep.test/v1",
        model="M1",
        output_jsonl=path,
        api_key_env="TEST_ONLY_KEY",
        sleep_seconds=0,
    )
    rows = load_jsonl(path)
    assert len(rows) == 1
    assert rows[0]["prediction"] == "fresh-ok"
    assert rows[0]["provider_model"] == "M1-2026"

    # Conflicting inputs for duplicate sample_id in the same batch must raise
    other = copy.deepcopy(sample)
    other["query"]["text"] = "different query"
    with pytest.raises(ValueError, match="Conflicting inputs"):
        runner.run_strategy_on_dataset(
            samples=[sample, other],
            strategy_name="S0",
            strategy_cfg=cfg,
            base_url="https://ep.test/v1",
            model="M1",
            output_jsonl=path,
            api_key_env="TEST_ONLY_KEY",
            sleep_seconds=0,
        )
