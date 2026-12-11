"""Wrong methods fail t07 to t09, and every planted fault in t09 matters."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ROOT, failed

from protengbench.core import registry
from protengbench.core.runner import LocalRunner
from protengbench.core.seeds import from_hex

BASE = ROOT / "validation" / "baselines"


def _dev(task_id: str, n: int) -> list[int]:
    lines = (ROOT / "tasks" / task_id / "tests" / "dev_seeds.txt").read_text().split()
    return [from_hex(x) for x in lines[:n]]


def _run_one_shot(task_id: str, script: Path, seed: int, tmp: Path) -> tuple[object, Path]:
    task = registry.get(task_id)
    case = task.make_case(seed)
    (tmp / "in").mkdir()
    (tmp / "out").mkdir()
    task.write_inputs(case, tmp / "in")
    proc = subprocess.run(
        [sys.executable, str(script), "--indir", str(tmp / "in"), "--outdir", str(tmp / "out")],
        capture_output=True,
        text=True,
        timeout=task.timeout_s * 2,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    return case, tmp / "out"


@pytest.mark.parametrize("baseline", ["naive_t07_orthobox.py", "naive_t07_nopbc.py"])
def test_t07_wrong_methods_fail_on_the_total(baseline: str, tmp_path: Path) -> None:
    task_id = "t07-crystal-lattice-contacts"
    case, out = _run_one_shot(task_id, BASE / baseline, _dev(task_id, 1)[0], tmp_path)
    assert "TOTAL" in failed(task_id, case, out)


@pytest.mark.parametrize("baseline", ["naive_t08_grid.py", "naive_t08_ofat.py"])
def test_t08_wrong_methods_rarely_pass_every_dev_seed(baseline: str, tmp_path: Path) -> None:
    """A fixed screen or one-factor-at-a-time search may pass an odd seed, but not all of them."""
    task = registry.get("t08-active-assay-campaign")
    outcomes = []
    for k, seed in enumerate(_dev("t08-active-assay-campaign", 8)):
        d = tmp_path / f"s{k}"
        d.mkdir()
        res = task.grade_case(BASE / baseline, seed, LocalRunner(), d)
        outcomes.append(not any(r.status.name == "FAIL" for r in res.results))
    assert not all(outcomes)


def _ablated(src: Path, edits: list[tuple[str, str]], dest: Path) -> Path:
    text = src.read_text()
    for old, new in edits:
        assert old in text, f"edit target not found: {old!r}"
        text = text.replace(old, new)
    dest.write_text(text)
    return dest


REF9 = ROOT / "tasks/t09-dirty-plate-potency/solution/plate_potency.py"

ABLATIONS = {
    # kind of fault -> (the reference with only that handling removed)
    "units": [("k = round(np.log10(ref_top / t))", "k = 0")],
    "swapped_controls": [("if np.median(pos) < np.median(neg):", "if False:")],
    "decimal_comma": [
        (
            'return float(t.replace(",", ".")) if comma else float(t)',
            'return float(t.replace(",", ""))',
        )
    ],
    "saturation": [
        ('        return "sat"', "        return 65535.0"),
        ('if any(w["signal"] == "sat" for w in rows):', "if False:"),
    ],
}


@pytest.mark.parametrize("kind", list(ABLATIONS))
def test_t09_each_fault_matters(kind: str, tmp_path: Path) -> None:
    """Remove one fix from the reference: potency accuracy must fail on a case with that fault."""
    task_id = "t09-dirty-plate-potency"
    task = registry.get(task_id)
    seeds = [s for s in _dev(task_id, 8) if kind in {k for _, k in task.make_case(s).faults}]
    assert seeds, f"no dev seed carries a {kind} fault"
    script = _ablated(REF9, ABLATIONS[kind], tmp_path / "ablated.py")
    work = tmp_path / "run"
    work.mkdir()
    case, out = _run_one_shot(task_id, script, seeds[0], work)
    codes = set(failed(task_id, case, out))
    assert codes & {"ACCURACY", "RANK"}, f"removing the {kind} fix left potency correct: {codes}"
