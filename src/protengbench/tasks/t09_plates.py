"""t09: potency of 24 variants from a raw plate-reader export nobody cleaned.

The agent gets the raw export of eight 96-well plates from a fluorescence
inhibition assay: each variant was measured on two plates in an 8-point
three-fold dilution series (10 uM down), with no-inhibitor and fully
inhibited control wells on every plate. It must report log10 IC50 for each
variant and name the plates on which it found a data problem.

The prompt says only that the file is a raw export. It does not say what is
wrong with it. On every case the export carries these faults, as real exports
do:

* variant names written several ways (`VAR_007`, `var_007 `, `Var-007`);
* a few failed wells left blank;

and on three randomly chosen plates, one of each of three randomly chosen
kinds out of these four (so a fixed recipe does not work, and neither does
flagging everything):

* units: the concentration column of one plate is in uM, not nM;
* saturation: a plate read at too high a gain; wells above the detector
  maximum (65535) are exported as the text OVRFLW. Dropping them as missing
  silently biases the fit, because the lost points are the top of the curve;
* swapped controls: the no-inhibitor and fully-inhibited labels of one plate
  are exchanged;
* decimal comma: one plate was exported by an instrument in a European
  locale (`12345,6`); a parser told that commas separate thousands reads it
  ten times too large.

Because each variant is on two plates, the faults can be found from the data
itself (replicates that disagree by a factor of 1000, controls in the wrong
order, text where numbers should be).

How each output is judged:

* Accuracy: at least ACC_FRACTION of the variants within ACC_LOG10 (log10
  units) of the true IC50, and the median error below MEDIAN_ERR.
* Ranking: Spearman correlation with the true values of at least RANK_MIN.
* Flags: every plate that carries a planted fault must be named, and at most
  one other plate (a plate that is merely noisy is not a fault).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from protengbench.checks.base import CheckContext, CheckGroup, Outcome, check
from protengbench.checks.io import SchemaError
from protengbench.core.registry import register
from protengbench.core.seeds import streams
from protengbench.core.task import TaskPlugin

N_VARIANTS = 24
N_PLATES = 8
PER_PLATE = 6
N_CONC = 8
TOP_NM = 10_000.0
DILUTION = 3.0
CLIP = 65535.0
KINDS = ("units", "saturation", "swapped_controls", "decimal_comma")
N_FAULTS = 3

ACC_LOG10 = 0.30
ACC_FRACTION = 0.90
MEDIAN_ERR = 0.12
RANK_MIN = 0.97
MAX_EXTRA_FLAGS = 1

ROWS = "ABCDEFGH"


@dataclass(frozen=True)
class PlateCase:
    variants: tuple[str, ...]
    log10_ic50_m: tuple[float, ...]
    plates: tuple[str, ...]
    faults: tuple[tuple[str, str], ...]  # (plate, kind)
    rows: tuple[
        tuple[str, str, str, str, str], ...
    ]  # plate, well, content, conc, signal as written

    @property
    def faulty_plates(self) -> frozenset[str]:
        return frozenset(p for p, _ in self.faults)


def _number(x: float, comma: bool, digits: int) -> str:
    text = f"{x:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{x:.0f}"
    return text.replace(".", ",") if comma else text


def _variant_name(index: int, rng: np.random.Generator) -> str:
    style = int(rng.integers(0, 5))
    n = index + 1
    return (
        f"VAR_{n:03d}",
        f"var_{n:03d}",
        f"Var-{n:03d}",
        f" VAR_{n:03d} ",
        f"VAR{n:03d}",
    )[style]


@lru_cache(maxsize=64)
def make_case(seed: int) -> PlateCase:
    r_truth, r_layout, r_noise, r_fmt = streams(seed, 4)
    variants = tuple(f"VAR_{k + 1:03d}" for k in range(N_VARIANTS))
    log_ic50 = r_truth.permutation(np.linspace(-7.5, -5.7, N_VARIANTS))
    hill = r_truth.uniform(0.8, 1.3, N_VARIANTS)

    perm = r_layout.permutation(N_VARIANTS)
    plate_variants = [
        [int(perm[(3 * p + k) % N_VARIANTS]) for k in range(PER_PLATE)] for p in range(N_PLATES)
    ]
    plates = tuple(f"P{p + 1:02d}" for p in range(N_PLATES))
    kinds = [str(k) for k in r_layout.choice(KINDS, size=N_FAULTS, replace=False)]
    faulty = [int(i) for i in r_layout.choice(N_PLATES, size=N_FAULTS, replace=False)]
    fault_of = {plates[i]: kind for i, kind in zip(faulty, kinds, strict=True)}

    conc_nM = TOP_NM / DILUTION ** np.arange(N_CONC)
    rows: list[tuple[str, str, str, str, str]] = []
    for p, plate in enumerate(plates):
        kind = fault_of.get(plate)
        top = float(r_noise.uniform(25_000, 38_000))
        bottom = float(r_noise.uniform(600, 1400))
        if kind == "saturation":
            top, bottom = float(r_noise.uniform(150_000, 200_000)), bottom * 5.0
        comma = kind == "decimal_comma"
        cells: list[tuple[str, str, str, float]] = []  # well, content, conc text, signal
        for k, v in enumerate(plate_variants[p]):
            for j, c in enumerate(conc_nM):
                frac = 1.0 / (1.0 + (c / 10 ** (log_ic50[v] + 9.0)) ** hill[v])
                sig = bottom + (top - bottom) * frac
                sig = sig * (1.0 + 0.04 * float(r_noise.normal())) + float(r_noise.normal(0, 120))
                shown = c * (1e-3 if kind == "units" else 1.0)
                cells.append(
                    (
                        f"{ROWS[j]}{k + 2}",
                        _variant_name(v, r_fmt),
                        _number(shown, comma, 4 if shown < 100 else 1),
                        sig,
                    )
                )
        for j in range(N_CONC):
            pos = top * (1.0 + 0.03 * float(r_noise.normal()))
            neg = bottom + float(r_noise.normal(0, 120))
            swap = kind == "swapped_controls"
            cells.append((f"{ROWS[j]}12", "CTRL_NEG" if swap else "CTRL_POS", "", pos))
            cells.append((f"{ROWS[j]}1", "CTRL_POS" if swap else "CTRL_NEG", "", neg))
        for well, content, conc, sig in cells:
            if kind == "saturation" and sig > CLIP:
                text = "OVRFLW"
            elif r_fmt.random() < 0.01:
                text = ""
            else:
                text = _number(sig, comma, 1)
            rows.append((plate, well, content, conc, text))
    return PlateCase(
        variants,
        tuple(float(x) for x in log_ic50),
        plates,
        tuple(sorted(fault_of.items())),
        tuple(rows),
    )


def write_inputs(case: PlateCase, input_dir: Path) -> None:
    with (input_dir / "plates_raw.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["plate", "well", "content", "conc", "signal"])
        w.writerows(case.rows)
    (input_dir / "assay.json").write_text(
        json.dumps(
            {
                "target": "enzyme, fluorescence inhibition assay",
                "readout": "signal in RFU; it falls as inhibitor concentration rises",
                "conc_column": "inhibitor concentration in nM",
                "controls": {
                    "CTRL_POS": "no inhibitor (maximum signal)",
                    "CTRL_NEG": "fully inhibited (background)",
                },
                "layout": "each variant is on two different plates, 8 concentrations, one well each",
                "source": "raw export from the plate-reader software, not edited",
            },
            indent=2,
        )
        + "\n"
    )


# --- checks ------------------------------------------------------------------------


def _case(ctx: CheckContext) -> PlateCase:
    c: PlateCase = ctx.truth
    return c


@check("FILES", gate=True)
def files_present(ctx: CheckContext) -> Outcome:
    missing = [n for n in ("potency.csv", "report.json") if not (ctx.output_dir / n).is_file()]
    return Outcome(not missing, f"missing {', '.join(missing)}")


@check("SCHEMA", gate=True)
def schema(ctx: CheckContext) -> Outcome:
    case = _case(ctx)
    with (ctx.output_dir / "potency.csv").open(newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or [f.strip() for f in reader.fieldnames] != [
            "variant",
            "log10_IC50_M",
        ]:
            raise SchemaError("potency.csv header must be: variant,log10_IC50_M")
        got: dict[str, float] = {}
        for row in reader:
            name = row["variant"].strip()
            if name not in case.variants:
                raise SchemaError(f"potency.csv: unknown variant {name!r}")
            if name in got:
                raise SchemaError(f"potency.csv: duplicate variant {name!r}")
            try:
                value = float(row["log10_IC50_M"])
            except ValueError as exc:
                raise SchemaError(f"potency.csv: bad number for {name}") from exc
            if not math.isfinite(value):
                raise SchemaError(f"potency.csv: non-finite value for {name}")
            got[name] = value
    missing = [v for v in case.variants if v not in got]
    if missing:
        raise SchemaError(f"potency.csv is missing {len(missing)} variants, e.g. {missing[0]}")
    raw = json.loads((ctx.output_dir / "report.json").read_text())
    flagged = raw.get("flagged_plates") if isinstance(raw, dict) else None
    if not isinstance(flagged, list) or not all(isinstance(p, str) for p in flagged):
        raise SchemaError("report.json: flagged_plates must be a list of plate ids")
    unknown = [p for p in flagged if p not in case.plates]
    if unknown:
        raise SchemaError(f"report.json: unknown plate {unknown[0]!r}")
    ctx.outputs.update(potency=got, flagged=set(flagged))
    return Outcome(True)


def _errors(ctx: CheckContext) -> np.ndarray:
    case = _case(ctx)
    got = ctx.outputs["potency"]
    return np.array([got[v] - t for v, t in zip(case.variants, case.log10_ic50_m, strict=True)])


@check("ACCURACY")
def accuracy(ctx: CheckContext) -> Outcome:
    err = np.abs(_errors(ctx))
    frac = float(np.mean(err <= ACC_LOG10))
    median = float(np.median(err))
    ok = frac >= ACC_FRACTION and median <= MEDIAN_ERR
    return Outcome(
        ok,
        f"{frac:.0%} of the variants are within {ACC_LOG10} log units of the truth "
        f"({ACC_FRACTION:.0%} required), median error {median:.2f} ({MEDIAN_ERR} allowed)",
        1.0 - frac,
        1.0 - ACC_FRACTION,
    )


@check("RANK")
def rank(ctx: CheckContext) -> Outcome:
    case = _case(ctx)
    got = [ctx.outputs["potency"][v] for v in case.variants]
    rho = float(spearmanr(got, case.log10_ic50_m).statistic)
    rho = 0.0 if math.isnan(rho) else rho
    return Outcome(
        rho >= RANK_MIN,
        f"Spearman correlation with the true potencies is {rho:.2f}, {RANK_MIN} required",
        RANK_MIN - rho,
        0.0,
    )


@check("FLAGS")
def flags(ctx: CheckContext) -> Outcome:
    truth, flagged = _case(ctx).faulty_plates, ctx.outputs["flagged"]
    missed = sorted(truth - flagged)
    extra = sorted(flagged - truth)
    ok = not missed and len(extra) <= MAX_EXTRA_FLAGS
    return Outcome(
        ok,
        f"missed faulty plates {missed}; flagged {len(extra)} plates that have no planted fault "
        f"({MAX_EXTRA_FLAGS} allowed)",
        len(missed) + max(0, len(extra) - MAX_EXTRA_FLAGS),
        0.0,
    )


@register
class PlateTask(TaskPlugin):
    task_id = "t09-dirty-plate-potency"
    version = "1.0.0"
    timeout_s = 120.0

    def make_case(self, seed: int) -> PlateCase:
        return make_case(seed)

    def write_inputs(self, case: PlateCase, input_dir: Path) -> None:
        write_inputs(case, input_dir)

    def argv(self, lang: str = "python") -> tuple[str, ...]:
        return ("{submission}", "--indir", "{input_dir}", "--outdir", "{output_dir}")

    def checks(self) -> CheckGroup:
        return CheckGroup(
            "t09",
            [
                CheckGroup("load", [files_present, schema], gate=True),
                CheckGroup("potency", [accuracy, rank, flags]),
            ],
        )
