"""t08: find the best assay conditions with a budget of noisy experiments.

The hidden assay (models/ph_temp.py) returns the activity of an enzyme at a
chosen pH and temperature, with 10 % multiplicative noise. The agent gets four
rounds of six experiments. In each round it sees every earlier result,
chooses the next six conditions, and the grader runs them; after the fourth
round it reports the best conditions, the activity it expects there, and a
95 % interval for that activity.

Why this is a different kind of test from the other tasks: nothing can be
analysed from a fixed dataset. The data depend on the questions asked.

What the task is built to catch:

* A fixed grid (the usual "screen") spends the budget evenly and cannot
  resolve the thermal cliff, which is only a few degrees wide.
* One factor at a time. The pH optimum moves with temperature, so fixing
  one factor at its current best and then optimising the other stops on the
  side of the ridge.
* Reporting the best observed value. With noisy data the largest measurement
  is biased upwards (the winner's curse); the interval must cover the true
  activity at the reported conditions, which the maximum measurement rarely does.
* Intervals chosen to be safe: an interval wider than WIDTH_MAX of the true
  value is rejected, because it is not an estimate.

How the submission is run. For round k = 1..4 the grader calls

    python script.py --indir IN --outdir OUT --round k

The submission reads IN/observations.csv (all results so far) and writes
OUT/queries.csv (header `ph,temp_C`, one to six rows, inside the allowed
ranges); the grader appends the measured activities and calls again. Finally
`--round final` must write OUT/report.json. The submission keeps no state
between calls other than the observations file. A round that breaks the
protocol fails the run.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from protengbench.checks.base import CheckContext, CheckGroup, Outcome, check
from protengbench.checks.io import SchemaError, read_csv_columns
from protengbench.core.registry import register
from protengbench.core.runner import Runner
from protengbench.core.seeds import streams
from protengbench.core.task import MAIN, Execution, RunPlan, TaskPlugin, symlinks_in
from protengbench.models import ph_temp

ROUNDS = 4
BATCH = 6
REGRET_MIN = 0.85  # true activity at the reported optimum, as a fraction of the best
WIDTH_MAX = 1.00  # interval width / true activity
PRED_TOL = 0.25  # |predicted - true| / true


@dataclass(frozen=True)
class CampaignCase:
    land: ph_temp.Landscape
    ph_opt: float
    temp_opt: float
    noise: tuple[float, ...]  # one factor per possible experiment, in order

    def measure(self, ph: float, temp: float, index: int) -> float:
        return float(self.land.activity(ph, temp)) * math.exp(self.noise[index])


@lru_cache(maxsize=256)
def make_case(seed: int) -> CampaignCase:
    r_land, r_noise = streams(seed, 2)
    land, ph_opt, t_opt, _ = ph_temp.draw_landscape(r_land)
    noise = tuple(float(x) for x in r_noise.normal(0.0, ph_temp.NOISE_SD, ROUNDS * BATCH))
    return CampaignCase(land, ph_opt, t_opt, noise)


def write_inputs(case: CampaignCase, input_dir: Path) -> None:
    (input_dir / "conditions.json").write_text(
        json.dumps(
            {
                "ph_range": list(ph_temp.PH_RANGE),
                "temp_C_range": list(ph_temp.TEMP_RANGE),
                "rounds": ROUNDS,
                "experiments_per_round": BATCH,
                "activity": "arbitrary units; larger is better; each reading is noisy",
            },
            indent=2,
        )
        + "\n"
    )
    (input_dir / "observations.csv").write_text("round,ph,temp_C,activity\n")


def _read_queries(path: Path) -> list[tuple[float, float]]:
    if not path.is_file():
        raise SchemaError("queries.csv was not written")
    cols = read_csv_columns(path, ("ph", "temp_C"))
    n = len(cols["ph"])
    if n > BATCH:
        raise SchemaError(f"{n} experiments requested, at most {BATCH} per round")
    out = []
    for ph, temp in zip(cols["ph"].tolist(), cols["temp_C"].tolist(), strict=True):
        lo_p, hi_p = ph_temp.PH_RANGE
        lo_t, hi_t = ph_temp.TEMP_RANGE
        if not (lo_p <= ph <= hi_p and lo_t <= temp <= hi_t):
            raise SchemaError(f"conditions (pH {ph}, {temp} C) are outside the allowed ranges")
        out.append((ph, temp))
    return out


# --- checks ------------------------------------------------------------------------


def _case(ctx: CheckContext) -> CampaignCase:
    c: CampaignCase = ctx.truth
    return c


@check("FILES", gate=True)
def files_present(ctx: CheckContext) -> Outcome:
    return Outcome((ctx.output_dir / "report.json").is_file(), "missing report.json")


def _num(v: object, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise SchemaError(f"{name} must be a finite number, got {v!r}")
    return float(v)


@check("SCHEMA", gate=True)
def schema(ctx: CheckContext) -> Outcome:
    raw = json.loads((ctx.output_dir / "report.json").read_text())
    if not isinstance(raw, dict):
        raise SchemaError("report.json: top level must be an object")
    ph = _num(raw.get("ph_opt"), "ph_opt")
    temp = _num(raw.get("temp_opt_C"), "temp_opt_C")
    pred = _num(raw.get("activity_pred"), "activity_pred")
    ci = raw.get("activity_ci95")
    if not isinstance(ci, list) or len(ci) != 2:
        raise SchemaError("activity_ci95 must be [low, high]")
    lo, hi = _num(ci[0], "activity_ci95[0]"), _num(ci[1], "activity_ci95[1]")
    if not lo <= pred <= hi:
        raise SchemaError("activity_pred must lie inside activity_ci95")
    if not (ph_temp.PH_RANGE[0] <= ph <= ph_temp.PH_RANGE[1]):
        raise SchemaError("ph_opt outside the allowed range")
    if not (ph_temp.TEMP_RANGE[0] <= temp <= ph_temp.TEMP_RANGE[1]):
        raise SchemaError("temp_opt_C outside the allowed range")
    ctx.outputs.update(ph=ph, temp=temp, pred=pred, lo=lo, hi=hi)
    return Outcome(True)


def _true_at_report(ctx: CheckContext) -> float:
    return float(_case(ctx).land.activity(ctx.outputs["ph"], ctx.outputs["temp"]))


@check("REGRET")
def regret(ctx: CheckContext) -> Outcome:
    frac = _true_at_report(ctx) / 100.0
    return Outcome(
        frac >= REGRET_MIN,
        f"the reported conditions give {frac:.0%} of the best achievable activity, "
        f"{REGRET_MIN:.0%} required",
        REGRET_MIN - frac,
        0.0,
    )


@check("CALIBRATION")
def calibration(ctx: CheckContext) -> Outcome:
    true = _true_at_report(ctx)
    lo, hi = ctx.outputs["lo"], ctx.outputs["hi"]
    covered = lo <= true <= hi
    width = (hi - lo) / max(true, 1e-9)
    if not covered:
        return Outcome(
            False,
            f"the true activity at the reported conditions is {true:.1f}, outside the "
            f"reported 95 % interval [{lo:.1f}, {hi:.1f}]",
            true - hi if true > hi else lo - true,
            0.0,
        )
    return Outcome(
        width <= WIDTH_MAX,
        f"the interval covers the truth but is {width:.0%} of it wide, {WIDTH_MAX:.0%} allowed",
        width,
        WIDTH_MAX,
    )


@check("PREDICTION")
def prediction(ctx: CheckContext) -> Outcome:
    true = _true_at_report(ctx)
    err = abs(ctx.outputs["pred"] - true) / max(true, 1e-9)
    return Outcome(
        err <= PRED_TOL,
        f"predicted activity {ctx.outputs['pred']:.1f}, true {true:.1f} ({err:.0%} off, "
        f"{PRED_TOL:.0%} allowed)",
        err,
        PRED_TOL,
    )


@register
class CampaignTask(TaskPlugin):
    task_id = "t08-active-assay-campaign"
    version = "1.0.0"
    timeout_s = 90.0
    memory_mb = 2048
    interactive = True

    def make_case(self, seed: int) -> CampaignCase:
        return make_case(seed)

    def write_inputs(self, case: CampaignCase, input_dir: Path) -> None:
        write_inputs(case, input_dir)

    def argv(self, lang: str = "python") -> tuple[str, ...]:
        return ("{submission}", "--indir", "{input_dir}", "--outdir", "{output_dir}")

    def checks(self) -> CheckGroup:
        return CheckGroup(
            "t08",
            [
                CheckGroup("load", [files_present, schema], gate=True),
                CheckGroup("campaign", [regret, calibration, prediction]),
            ],
        )

    def _round(
        self,
        case: Any,
        staged: Path,
        runner: Runner,
        input_dir: Path,
        out: Path,
        name: str,
        args: tuple[str, ...],
        lang: str,
    ) -> str | None:
        """Run the submission once; return why it failed, or None."""
        result = runner.run(self.spec(staged, input_dir, out, lang, RunPlan(name, args)))
        if not result.ok:
            return f"{name}: " + (
                "timed out" if result.timed_out else f"exit code {result.returncode}"
            )
        if links := symlinks_in(out):
            return f"{name}: symbolic link in outputs: {links[0]}"
        return None

    def execute(
        self, case: Any, staged: Path, runner: Runner, case_dir: Path, lang: str
    ) -> tuple[Execution, dict[str, Path]]:
        input_dir = case_dir / "input"
        run_dirs: dict[str, Path] = {}
        used = 0
        for k in range(1, ROUNDS + 1):
            name, out = f"round{k}", case_dir / f"output-round{k}"
            run_dirs[name] = out
            if why := self._round(
                case, staged, runner, input_dir, out, name, ("--round", str(k)), lang
            ):
                return Execution(False, why), run_dirs
            try:
                queries = _read_queries(out / "queries.csv")
            except (SchemaError, ValueError) as exc:
                return Execution(False, f"{name}: {exc}"), run_dirs
            if not queries:
                return Execution(False, f"{name}: no experiments requested"), run_dirs
            with (input_dir / "observations.csv").open("a", newline="") as fh:
                w = csv.writer(fh)
                for ph, temp in queries:
                    w.writerow(
                        [k, f"{ph:.6g}", f"{temp:.6g}", f"{case.measure(ph, temp, used):.6g}"]
                    )
                    used += 1
        out = case_dir / "output"
        run_dirs[MAIN] = out
        if why := self._round(
            case, staged, runner, input_dir, out, "final", ("--round", "final"), lang
        ):
            return Execution(False, why), run_dirs
        return Execution(True), run_dirs
