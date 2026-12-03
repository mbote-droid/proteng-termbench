"""The Gemini provider must send each tool call's thoughtSignature back on later turns."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent_eval"))
spec = importlib.util.spec_from_file_location("providers", ROOT / "agent_eval" / "providers.py")
assert spec and spec.loader
providers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(providers)

TOOL = {"name": "bash", "description": "run", "parameters": {"type": "object", "properties": {}}}


def _client(monkeypatch: pytest.MonkeyPatch, replies: list[dict[str, Any]], seen: list[Any]) -> Any:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> Any:
        seen.append(body)
        return replies.pop(0)

    monkeypatch.setattr(providers, "_post", fake_post)
    return providers.Gemini("gemini-test", "system", TOOL, 5.0)


def _reply(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
    }


def test_signature_is_kept_and_sent_back(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    first = _reply(
        [{"functionCall": {"name": "bash", "args": {"command": "ls"}}, "thoughtSignature": "SIG1"}]
    )
    client = _client(monkeypatch, [first, _reply([{"text": "done"}])], seen)
    messages: list[dict[str, Any]] = [{"role": "user", "text": "go"}]
    reply = client.step(messages, 100)
    assert reply["calls"][0]["signature"] == "SIG1"
    messages += [
        {"role": "assistant", "text": reply["text"], "calls": reply["calls"]},
        {"role": "tool", "id": "call0", "name": "bash", "output": "a.txt"},
    ]
    client.step(messages, 100)
    model_turn = next(c for c in seen[1]["contents"] if c["role"] == "model")
    call_part = next(p for p in model_turn["parts"] if "functionCall" in p)
    assert call_part["thoughtSignature"] == "SIG1"


def test_no_signature_is_not_invented(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    first = _reply([{"functionCall": {"name": "bash", "args": {"command": "ls"}}}])
    client = _client(monkeypatch, [first, _reply([{"text": "done"}])], seen)
    messages: list[dict[str, Any]] = [{"role": "user", "text": "go"}]
    reply = client.step(messages, 100)
    assert "signature" not in reply["calls"][0]
    messages += [
        {"role": "assistant", "text": "", "calls": reply["calls"]},
        {"role": "tool", "id": "call0", "name": "bash", "output": "x"},
    ]
    client.step(messages, 100)
    model_turn = next(c for c in seen[1]["contents"] if c["role"] == "model")
    assert "thoughtSignature" not in model_turn["parts"][0]
