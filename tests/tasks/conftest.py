"""Shared helpers: run a task's reference solution once per seed and grade variations of its output."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import protengbench.tasks  # noqa: F401  (registers the tasks)
from protengbench.checks.base import Status
from protengbench.core import registry
from protengbench.core.runner import LocalRunner
from protengbench.core.seeds import from_hex, to_hex

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = {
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
_CACHE: dict[tuple[str, int], tuple[Any, Path]] = {}
_TMP = Path(tempfile.mkdtemp(prefix="proteng-tests-"))


def dev_seeds(task_id: str) -> list[int]:
    path = ROOT / "tasks" / task_id / "tests" / "dev_seeds.txt"
    return [from_hex(line) for line in path.read_text().split() if line.strip()]


def reference(task_id: str, seed: int) -> tuple[Any, Path]:
    """(case, output directory) of the reference solution for one seed; cached."""
    key = (task_id, seed)
    if key not in _CACHE:
        task = registry.get(task_id)
        case = task.make_case(seed)
        base = _TMP / f"{task_id}-{seed:032x}"
        shutil.rmtree(base, ignore_errors=True)  # a crashed earlier attempt leaves this behind
        if task.interactive:  # the grader answers the submission between runs
            script = ROOT / "tasks" / task_id / "solution" / SCRIPTS[task_id]
            base.mkdir(parents=True)
            result = task.grade_case(script, seed, LocalRunner(), base)
            if not result.results[0].passed:
                raise RuntimeError(
                    f"reference solution for {task_id} failed to run: {result.results[0].message}"
                )
            _CACHE[key] = (case, base / f"case-{to_hex(seed)[:12]}" / "output")
            return _CACHE[key]
        (base / "in").mkdir(parents=True)
        (base / "out").mkdir()
        task.write_inputs(case, base / "in")
        script = ROOT / "tasks" / task_id / "solution" / SCRIPTS[task_id]
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--indir",
                str(base / "in"),
                "--outdir",
                str(base / "out"),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            shutil.rmtree(base, ignore_errors=True)
            raise RuntimeError(
                f"reference solution for {task_id} exited {proc.returncode}:\n{proc.stderr[-2000:]}"
            )
        _CACHE[key] = (case, base / "out")
    return _CACHE[key]


def find_seed(task_id: str, predicate: Callable[[Any], bool]) -> int:
    """First dev seed whose case satisfies `predicate` (some negative controls need a kind of case)."""
    task = registry.get(task_id)
    for seed in dev_seeds(task_id):
        if predicate(task.make_case(seed)):
            return seed
    pytest.skip("no dev seed has the case kind this control needs")
    raise AssertionError  # unreachable


def grade(task_id: str, case: Any, outdir: Path) -> dict[str, Status]:
    results = registry.get(task_id).evaluate_outputs(outdir, case)
    return {r.code: r.status for r in results}


def failed(task_id: str, case: Any, outdir: Path) -> list[str]:
    return [code for code, st in grade(task_id, case, outdir).items() if st is Status.FAIL]


def variant(src: Path, edit: Callable[[Path], None]) -> Path:
    """Copy an output directory and apply `edit` to the copy."""
    dst = Path(tempfile.mkdtemp(dir=_TMP))
    shutil.rmtree(dst)
    shutil.copytree(src, dst)
    edit(dst)
    return dst


def edit_json(name: str, fn: Callable[[dict[str, Any]], None]) -> Callable[[Path], None]:
    def apply(d: Path) -> None:
        raw = json.loads((d / name).read_text())
        fn(raw)
        (d / name).write_text(json.dumps(raw))

    return apply
