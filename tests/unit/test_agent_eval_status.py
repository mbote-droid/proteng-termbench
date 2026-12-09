"""Run outcomes in the agent harness: what counts as a result and what does not."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent_eval"))
spec = importlib.util.spec_from_file_location("harness", ROOT / "agent_eval" / "harness.py")
assert spec and spec.loader
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


@pytest.mark.parametrize(
    ("end", "exists", "msgs", "status", "valid"),
    [
        ("api_error", False, [], "api_error", False),
        ("no_tool_call", False, [], "gave_up_no_tool_call", True),
        ("max_turns", False, [], "max_turns_no_submission", True),
        ("no_tool_call", True, [], "completed", True),
        ("no_tool_call", True, ["main: timed out"], "submission_timed_out", True),
        ("no_tool_call", True, ["main: exit code -9"], "submission_killed", True),
        ("no_tool_call", True, ["main: exit code 1"], "submission_crashed", True),
    ],
)
def test_classify_run(end: str, exists: bool, msgs: list[str], status: str, valid: bool) -> None:
    got_status, got_valid, detail = harness.classify_run(end, exists, msgs)
    assert (got_status, got_valid) == (status, valid)
    assert detail


class _Failing:
    def step(self, messages: list[dict[str, Any]], max_tokens: int) -> dict[str, Any]:
        raise RuntimeError("HTTP 503 from provider")


def test_provider_error_is_recorded_not_raised(tmp_path: Path) -> None:
    args = argparse.Namespace(max_turns=5, max_tokens=10, command_timeout=5.0)
    log = io.StringIO()
    stats = harness.agent_loop(_Failing(), "go", tmp_path, log, args)
    assert stats["end"] == "api_error"
    assert "503" in stats["error"]
    assert json.loads(log.getvalue())["role"] == "error"


def test_summary_excludes_invalid_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(harness, "RESULTS", tmp_path)
    rows = [
        {"reward": 1, "failing_codes": [], "run_status": "completed", "valid": True, "turns": 10},
        {
            "reward": 0,
            "failing_codes": ["RANK"],
            "run_status": "completed",
            "valid": True,
            "turns": 20,
        },
        {"reward": 0, "failing_codes": [], "run_status": "api_error", "valid": False, "turns": 1},
        {
            "reward": 0,
            "failing_codes": ["NO_SUBMISSION"],
            "run_status": "gave_up_no_tool_call",
            "valid": True,
            "turns": 2,
        },
    ]
    for i, r in enumerate(rows):
        d = tmp_path / "m" / "t" / f"attempt-{i}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"model": "m", "task": "t", **r}))
    harness.summarise()
    line = capsys.readouterr().out.splitlines()[-1]
    assert "| 3 of 4 |" in line  # the api_error attempt is not counted
    assert "| 33% |" in line  # 1 pass out of 3 valid attempts
    assert "gave_up_no_tool_call x1" in line
    assert "1 invalid" in line


def test_old_summaries_without_status_still_summarise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(harness, "RESULTS", tmp_path)
    d = tmp_path / "m" / "t" / "attempt-1"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(
        json.dumps({"model": "m", "task": "t", "reward": 0, "failing_codes": ["RANK"], "turns": 5})
    )
    harness.summarise()
    assert "| 0% |" in capsys.readouterr().out
