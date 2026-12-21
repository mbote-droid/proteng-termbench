"""The harness records which model answered, and the OpenAI-compatible back end works."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent_eval"))


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "agent_eval" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


providers = _load("providers")
harness = _load("harness")

TOOL = {"name": "bash", "description": "run", "parameters": {"type": "object", "properties": {}}}


@pytest.mark.parametrize(
    ("asked", "answered", "same"),
    [
        ("gemini-2.5-flash", "gemini-2.5-flash", True),
        ("gemini-2.5-flash", "gemini-3.5-flash-lite", False),
        ("qwen/qwen-2.5-72b-instruct:free", "qwen/qwen-2.5-72b-instruct", True),
        ("qwen/qwen-2.5-72b-instruct", "qwen/qwen-2.5-72b-instruct-20240919", True),
        ("qwen2.5:3b", "qwen2.5:3b", True),
        ("gemini-2.5-pro", "gemini-3.8-flash", False),
        ("anything", "", True),
    ],
)
def test_same_model(asked: str, answered: str, same: bool) -> None:
    assert providers.same_model(asked, answered) is same


def test_gemini_reports_served_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    reply = {
        "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
        "usageMetadata": {},
        "modelVersion": "gemini-3.5-flash-lite",
    }
    monkeypatch.setattr(providers, "_post", lambda *a, **k: reply)
    out = providers.Gemini("gemini-2.5-flash", "s", TOOL, 5.0).step(
        [{"role": "user", "text": "go"}], 10
    )
    assert out["served_model"] == "gemini-3.5-flash-lite"


def test_ollama_reports_served_model(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = {"message": {"content": "hi"}, "model": "qwen2.5:3b", "done_reason": "stop"}
    monkeypatch.setattr(providers, "_post", lambda *a, **k: reply)
    out = providers.Ollama("qwen2.5:3b", "s", TOOL, 2048, 5.0).step(
        [{"role": "user", "text": "go"}], 10
    )
    assert out["served_model"] == "qwen2.5:3b"


def _compat(monkeypatch: pytest.MonkeyPatch, replies: list[Any], seen: list[Any]) -> Any:
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> Any:
        seen.append((url, body, headers))
        return replies.pop(0)

    monkeypatch.setattr(providers, "_post", fake_post)
    return providers.make(
        "openrouter", "meta-llama/llama-3.3-70b-instruct:free", "sys", TOOL, num_ctx=0, timeout=5.0
    )


def test_openai_compatible_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    first = {
        "model": "meta-llama/llama-3.3-70b-instruct",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "abc",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }
    done = {"model": "m", "choices": [{"finish_reason": "stop", "message": {"content": "done"}}]}
    client = _compat(monkeypatch, [first, done], seen)
    messages: list[dict[str, Any]] = [{"role": "user", "text": "go"}]
    reply = client.step(messages, 100)
    assert reply["calls"] == [{"id": "abc", "name": "bash", "args": {"command": "ls"}}]
    assert (reply["input_tokens"], reply["output_tokens"]) == (7, 3)
    assert reply["served_model"] == "meta-llama/llama-3.3-70b-instruct"
    messages += [
        {"role": "assistant", "text": reply["text"], "calls": reply["calls"]},
        {"role": "tool", "id": "abc", "name": "bash", "output": "a.txt"},
    ]
    client.step(messages, 100)
    url, body, headers = seen[1]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["Authorization"] == "Bearer k"
    assistant = body["messages"][2]
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"command": "ls"}'
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "abc", "content": "a.txt"}


def test_malformed_tool_arguments_do_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "tool_calls": [{"id": "x", "function": {"name": "bash", "arguments": "{oops"}}]
                },
            }
        ]
    }
    client = _compat(monkeypatch, [bad], [])
    reply = client.step([{"role": "user", "text": "go"}], 10)
    assert reply["calls"][0]["args"] == {}


def test_missing_key_stops_with_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        providers.make("groq", "m", "s", TOOL, num_ctx=0, timeout=5.0)


def test_agent_loop_records_the_answering_model(tmp_path: Path) -> None:
    class Fake:
        def step(self, messages: list[Any], max_tokens: int) -> dict[str, Any]:
            return {
                "text": "done",
                "calls": [],
                "input_tokens": 1,
                "output_tokens": 1,
                "stop": "STOP",
                "served_model": "gemini-3.5-flash-lite",
            }

    a = argparse.Namespace(model="gemini-2.5-flash", max_turns=3, max_tokens=10, command_timeout=5)
    log = (tmp_path / "t.jsonl").open("w")
    stats = harness.agent_loop(Fake(), "do it", tmp_path, log, a)
    assert stats["served_models"] == ["gemini-3.5-flash-lite"]
    assert stats["model_matches"] is False


def test_summary_flags_a_model_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "m" / "t" / "attempt-1"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(
        json.dumps(
            {
                "task": "t",
                "model": "gemini-2.5-flash",
                "reward": 0,
                "failing_codes": [],
                "turns": 2,
                "run_status": "completed",
                "valid": True,
                "served_models": ["gemini-3.5-flash-lite"],
                "model_matches": False,
            }
        )
    )
    monkeypatch.setattr(harness, "RESULTS", tmp_path)
    harness.summarise()
    out = capsys.readouterr().out
    assert "answered as gemini-3.5-flash-lite" in out
    assert "different model" in out
