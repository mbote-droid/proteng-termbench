"""Evaluate a real AI agent on ProtEng-TermBench tasks.

Two ways to run agents:

1. Harbor (faithful; needs Docker): the task's own agent and verifier images,
   network off.
       harbor run -p tasks/t03-md-switch-kinetics -a claude-code -m <model>
2. This harness (no Docker; for development): a minimal tool-use agent loop
   against Ollama (local), Gemini (free tier) or Anthropic. The agent gets one tool, `bash`, running in a
   per-attempt workspace that stands in for /app, as the unprivileged
   `sandbox` user when run as root, with a per-command timeout and resource
   limits. When the agent stops (or hits the turn limit) its submission is
   graded by the real grader, sandboxed, on the chosen seeds.

       # local model, no key (ollama serve; ollama pull qwen2.5-coder:7b)
       uv run python agent_eval/harness.py --provider ollama --model qwen2.5-coder:7b \
           --task t05-qsar-scaffold-hop --attempts 3
       # Gemini free tier (key from the environment, never written to disk)
       export GEMINI_API_KEY=...
       uv run python agent_eval/harness.py --provider gemini --model gemini-2.5-flash \
           --task t05-qsar-scaffold-hop --attempts 3
       # Anthropic: --provider anthropic with ANTHROPIC_API_KEY, and `uv run --with 'anthropic>=1,<2'`
       uv run python agent_eval/harness.py --summarise

Differences from Harbor, stated rather than hidden: /app paths in the
instruction are rewritten to the workspace; the network is not disabled; the
agent shares the host kernel. Use Harbor for reported scores; use this to
iterate quickly.

Output per attempt, under results/agent_eval/<model>/<task>/attempt-<k>/:
transcript.jsonl (every message and tool result), the submission, the
grader's verdict.json and grade.log, and summary.json (reward, failing codes,
run_status, turns, tokens, seconds).

Two kinds of failure are kept apart. The failing codes are the grader's
scientific verdict (HONESTY, RANK, ...). `run_status` says how the run itself
ended: completed, gave_up_no_tool_call, max_turns_no_submission,
submission_timed_out, submission_killed, submission_crashed or api_error. Only
api_error is an infrastructure problem (the provider failed, so the model was
never really tested); those attempts are marked invalid and left out of the pass
rate. Everything else is a result about the model and counts.
"""

from __future__ import annotations

import argparse
import json
import os
import pwd
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import providers

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "agent_eval"
SANDBOX = "sandbox"
AGENT_PYTHON = Path("/opt/agent-python/bin/python")

SUBMISSION = {  # task -> submission path inside /app
    "t01-model-triage": "triage.py",
    "t02-stability-design": "design_variant.py",
    "t03-md-switch-kinetics": "switch_analysis.py",
    "t04-spr-kinetics": "spr_fit.py",
    "t05-qsar-scaffold-hop": "qsar_model.py",
    "t06-inhibitor-mechanism": "inhibitor_fit.py",
    "t07-crystal-lattice-contacts": "lattice_contacts.py",
    "t08-active-assay-campaign": "campaign.py",
    "t09-dirty-plate-potency": "plate_potency.py",
}

SYSTEM = (
    "You are an expert engineer working in a Linux terminal. You have one tool, `bash`, "
    "which runs a command in your working directory and returns its output. Work step by "
    "step: inspect files, write code, run and test it. When the task is complete, reply "
    "with a short summary and no tool call."
)
BASH_TOOL = {
    "name": "bash",
    "description": "Run a bash command in the task workspace. Output is truncated to 20000 characters.",
    "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string", "description": "the command to run"}},
        "required": ["command"],
    },
}
OUTPUT_LIMIT = 20_000


def prepare_workspace(task: str, root: Path) -> tuple[Path, str]:
    """Copy what the agent image contains and rewrite /app in the instruction."""
    task_dir = ROOT / "tasks" / task
    app = root / "app"
    app.mkdir(parents=True)
    for item in (task_dir / "environment").iterdir():
        if item.name == "Dockerfile":
            continue
        dest = app / item.name
        if item.is_dir():
            shutil.copytree(item, dest, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(item, dest)
    instruction = (task_dir / "instruction.md").read_text().replace("/app", str(app))
    if os.geteuid() == 0:
        try:
            uid = pwd.getpwnam(SANDBOX).pw_uid
        except KeyError:
            uid = None
        if uid is not None:
            for p in [root, *root.rglob("*")]:
                os.chown(p, uid, -1)
    return app, instruction


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20))


def run_bash(command: str, cwd: Path, timeout_s: float) -> str:
    user = SANDBOX if os.geteuid() == 0 else None
    path = os.environ.get("PATH", "/usr/bin:/bin")
    if AGENT_PYTHON.exists():
        path = f"{AGENT_PYTHON.parent}:/usr/local/bin:/usr/bin:/bin"
    env = {"PATH": path, "HOME": str(cwd), "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1"}
    try:
        proc = subprocess.run(
            ["bash", "-lc", command],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            user=user,
            preexec_fn=_limits,
            check=False,
        )
        out = proc.stdout
        if proc.stderr:
            out += f"\n[stderr]\n{proc.stderr}"
        out += f"\n[exit {proc.returncode}]"
    except subprocess.TimeoutExpired:
        out = f"[timed out after {timeout_s:g} s]"
    if len(out) > OUTPUT_LIMIT:
        half = OUTPUT_LIMIT // 2
        out = out[:half] + "\n...[truncated]...\n" + out[-half:]
    return out


_SUBMISSION_OUTCOMES = (  # first match wins; checked against the grader's RUN messages
    ("timed out", "submission_timed_out", "the submission ran past the task's time limit"),
    (
        "exit code -",
        "submission_killed",
        "the submission was killed (signal) for exceeding a CPU, memory or time limit",
    ),
    ("exit code", "submission_crashed", "the submission exited with an error on a hidden case"),
)


def classify_run(
    end: str, submission_exists: bool, run_messages: list[str] | None = None
) -> tuple[str, bool, str]:
    """How a run ended: (run_status, valid, detail).

    `valid` is False only when the provider failed, so the model never got a fair
    attempt. A submission killed for running past the task's CPU or time limit is a
    result about the model, not an infrastructure fault.
    """
    if end == "api_error":
        return "api_error", False, "the model provider returned an error; attempt not graded"
    if not submission_exists:
        if end == "max_turns":
            detail = "turn limit reached and the submission file was never written"
            return "max_turns_no_submission", True, detail
        detail = (
            "the model ended its turn without calling a tool and never wrote the submission file"
        )
        return "gave_up_no_tool_call", True, detail
    msgs = " ".join(run_messages or [])
    for needle, status, detail in _SUBMISSION_OUTCOMES:
        if needle in msgs:
            return status, True, detail
    return "completed", True, "the submission ran and was graded"


def agent_loop(client: Any, instruction: str, app: Path, log: Any, a: argparse.Namespace) -> dict:
    messages: list[dict[str, Any]] = [{"role": "user", "text": instruction}]
    usage = {"input_tokens": 0, "output_tokens": 0}
    turns, stop, end, error = 0, "max_turns", "max_turns", ""
    served: set[str] = set()
    while turns < a.max_turns:
        turns += 1
        try:
            reply = client.step(messages, a.max_tokens)
        except RuntimeError as exc:  # provider failure: not the model's fault
            stop, end, error = "api_error", "api_error", str(exc)[:500]
            log.write(json.dumps({"turn": turns, "role": "error", "error": error}) + "\n")
            break
        name = reply.get("served_model", "")
        if name and name not in served:
            served.add(name)
            if not providers.same_model(a.model, name):
                print(
                    f"warning: asked for {a.model!r} but the service answered as {name!r}",
                    file=sys.stderr,
                )
        usage["input_tokens"] += reply["input_tokens"]
        usage["output_tokens"] += reply["output_tokens"]
        messages.append({"role": "assistant", "text": reply["text"], "calls": reply["calls"]})
        log.write(json.dumps({"turn": turns, "role": "assistant", **reply}) + "\n")
        if not reply["calls"]:
            stop, end = reply["stop"], "no_tool_call"
            break
        for call in reply["calls"]:
            output = run_bash(str(call["args"].get("command", "")), app, a.command_timeout)
            messages.append(
                {"role": "tool", "id": call["id"], "name": call["name"], "output": output}
            )
            log.write(
                json.dumps({"turn": turns, "role": "tool", "input": call["args"], "output": output})
                + "\n"
            )
        log.flush()
    return {
        "turns": turns,
        "stop": stop,
        "end": end,
        "error": error,
        "served_models": sorted(served),
        "model_matches": all(providers.same_model(a.model, n) for n in served),
        **usage,
    }


def grade(task: str, submission: Path, seeds: Path, out: Path) -> dict:
    cmd = [
        sys.executable,
        "-m",
        "protengbench.tooling.cli",
        "grade",
        task,
        "--submission",
        str(submission),
        "--seeds",
        str(seeds),
        "--verdict",
        str(out / "verdict.json"),
    ]
    if os.geteuid() == 0:
        cmd += ["--sandbox-user", SANDBOX]
    if AGENT_PYTHON.exists():
        cmd += ["--python", str(AGENT_PYTHON)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    (out / "grade.log").write_text(proc.stdout + proc.stderr)
    if not (out / "verdict.json").exists():
        return {"reward": 0, "failing_codes": ["NO_VERDICT"]}
    verdict = json.loads((out / "verdict.json").read_text())
    codes = sorted(
        {r["code"] for c in verdict["cases"] for r in c["checks"] if r["status"] == "fail"}
    )
    run_messages = [
        r.get("message", "")
        for c in verdict["cases"]
        for r in c["checks"]
        if r["status"] == "fail" and r["code"] == "RUN"
    ]
    return {
        "reward": int(all(c["passed"] for c in verdict["cases"])),
        "failing_codes": codes,
        "run_messages": run_messages,
    }


def attempt(task: str, model: str, k: int, a: argparse.Namespace) -> dict:
    out = RESULTS / model.replace(":", "_").replace("/", "_") / task / f"attempt-{k}"
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="agent-"))
    work.chmod(0o755)
    app, instruction = prepare_workspace(task, work)
    t0 = time.time()
    with (out / "transcript.jsonl").open("w") as log:
        log.write(json.dumps({"role": "user", "content": instruction}) + "\n")
        client = providers.make(
            a.provider,
            model,
            SYSTEM,
            BASH_TOOL,
            num_ctx=a.num_ctx,
            timeout=a.request_timeout,
            base_url=a.base_url,
            key_env=a.api_key_env,
        )
        stats = agent_loop(client, instruction, app, log, a)
    sub = app / SUBMISSION[task]
    result: dict[str, Any]
    if stats["end"] == "api_error":
        result = {"reward": 0, "failing_codes": [], "run_messages": []}
    elif sub.exists():
        dest = out / "submission" / sub.name
        dest.parent.mkdir(exist_ok=True)
        if sub.is_dir():
            shutil.copytree(
                sub, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
            )
        else:
            shutil.copyfile(sub, dest)
        seeds = Path(a.seeds) if a.seeds else ROOT / "tasks" / task / "tests/dev_seeds.txt"
        result = grade(task, dest, seeds, out)
    else:
        result = {"reward": 0, "failing_codes": ["NO_SUBMISSION"], "run_messages": []}
    status, valid, detail = classify_run(stats["end"], sub.exists(), result.pop("run_messages", []))
    summary = {
        "task": task,
        "model": model,
        "provider": a.provider,
        "attempt": k,
        "seconds": round(time.time() - t0, 1),
        "run_status": status,
        "valid": valid,
        "status_detail": detail,
        **stats,
        **result,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    return summary


def summarise() -> None:
    by: dict[tuple[str, str], list[dict]] = {}
    for p in RESULTS.rglob("summary.json"):
        r = json.loads(p.read_text())
        by.setdefault((r["model"], r["task"]), []).append(r)
    print(
        "| model | task | valid attempts | pass rate | pass@k | failing codes (grader) "
        "| run outcomes | mean turns |"
    )
    print("|---|---|---|---|---|---|---|---|")
    mismatches: set[str] = set()
    for (model, task), rs in sorted(by.items()):
        valid = [r for r in rs if r.get("valid", True)]
        invalid = len(rs) - len(valid)
        counts: dict[str, int] = {}
        outcomes: dict[str, int] = {}
        for r in valid:
            for c in r["failing_codes"]:
                counts[c] = counts.get(c, 0) + 1
            status = r.get("run_status", "unknown")
            if status != "completed":
                outcomes[status] = outcomes.get(status, 0) + 1
        top = (
            ", ".join(f"{c} x{n}" for c, n in sorted(counts.items(), key=lambda x: -x[1])[:3])
            or "-"
        )
        out_s = ", ".join(f"{c} x{n}" for c, n in sorted(outcomes.items())) or "-"
        if invalid:
            out_s += f" (+{invalid} invalid: api_error, excluded)"
        n_valid = f"{len(valid)}" + (f" of {len(rs)}" if invalid else "")
        label = model
        if any(not r.get("model_matches", True) for r in rs):
            answered = sorted({n for r in rs for n in r.get("served_models", [])})
            label = f"{model} (answered as {', '.join(answered)})"
            mismatches.add(model)
        if valid:
            rate = f"{sum(r['reward'] for r in valid) / len(valid):.0%}"
            at_k = str(int(any(r["reward"] for r in valid)))
            turns = f"{sum(r['turns'] for r in valid) / len(valid):.0f}"
        else:
            rate = at_k = turns = "n/a"
        print(f"| {label} | {task} | {n_valid} | {rate} | {at_k} | {top} | {out_s} | {turns} |")
    if mismatches:
        print(
            "\nNote: for "
            + ", ".join(sorted(mismatches))
            + " the service reported a different model than the one requested. "
            "Treat those rows as results for the model named in brackets."
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", action="append", choices=sorted(SUBMISSION))
    ap.add_argument(
        "--provider",
        choices=["ollama", "gemini", "anthropic", "openrouter", "groq", "openai-compatible"],
        default="ollama",
    )
    ap.add_argument("--base-url", default="", help="override the endpoint (OpenAI-compatible only)")
    ap.add_argument(
        "--api-key-env", default="", help="name of the environment variable with the key"
    )
    ap.add_argument("--model")
    ap.add_argument("--num-ctx", type=int, default=16384, help="Ollama context window (tokens)")
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--seeds", help="seed file (default: the task's dev seeds)")
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--command-timeout", type=float, default=600.0)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    if a.summarise:
        summarise()
        return 0
    if not a.model or not a.task:
        ap.error("--model and --task are required")
    for task in a.task:
        for k in range(1, a.attempts + 1):
            s = attempt(task, a.model, k, a)
            print(
                f"{task} attempt {k}: reward {s['reward']} {s['failing_codes']} "
                f"[{s['run_status']}{'' if s['valid'] else ', INVALID'}] ({s['turns']} turns)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
