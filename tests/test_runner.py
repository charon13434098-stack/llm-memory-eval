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
