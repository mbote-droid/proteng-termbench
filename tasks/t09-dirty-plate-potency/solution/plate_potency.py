#!/usr/bin/env python3
"""Reference solution for t09: potency from a raw plate-reader export.

Clean first, then fit, and say what was found:

1. Names: `VAR_007`, `var_007 `, `Var-007` are one variant (keep the digits).
2. Numbers: a plate whose numbers contain a comma and no dot uses a decimal
   comma; `OVRFLW` is a saturated well, not a missing one; empty means a
   failed read.
3. Units: the top concentration should be the same on every plate; a plate
   a factor ~1000 away is in the wrong unit and is rescaled.
4. Controls: the no-inhibitor wells give the highest signal; if CTRL_POS reads
   lower than CTRL_NEG the labels are swapped.
5. Saturation: a plate with saturated wells cannot be normalised (its maximum
   control is off the detector), so it is set aside; every variant is on two
   plates, so the other plate still gives its potency.
6. Fit percent activity = 100 (signal - neg) / (pos - neg) against concentration
   with a one-site model (Hill slope free in 0.5 to 2.5); average log10 IC50
   over the usable plates.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def variant_id(text: str) -> str | None:
    m = re.search(r"(\d+)", text)
    if text.strip().upper().startswith("CTRL") or not m:
        return None
    return f"VAR_{int(m.group(1)):03d}"


def parse(text: str, comma: bool) -> float | str | None:
    t = text.strip()
    if not t:
        return None
    if t.upper().startswith("OVR"):
        return "sat"
    return float(t.replace(",", ".")) if comma else float(t)


def fit_log_ic50(conc_nM: np.ndarray, pct: np.ndarray) -> float:
    best = None
    for start in np.log10(np.array([30.0, 100.0, 300.0, 1000.0, 3000.0])):

        def resid(p: np.ndarray) -> np.ndarray:
            return 100.0 / (1.0 + (conc_nM / 10 ** p[0]) ** p[1]) - pct

        r = least_squares(
            resid, [start, 1.0], bounds=([-1.0, 0.5], [6.0, 2.5]), loss="soft_l1", f_scale=5.0
        )
        if best is None or r.cost < best.cost:
            best = r
    assert best is not None
    return float(best.x[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    indir, outdir = Path(args.indir), Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    raw = list(csv.DictReader((indir / "plates_raw.csv").open(newline="")))
    plates = sorted({r["plate"] for r in raw})
    flagged: set[str] = set()

    comma_plates = {
        p
        for p in plates
        if any(
            "," in r["signal"] + r["conc"] and "." not in r["signal"] + r["conc"]
            for r in raw
            if r["plate"] == p
        )
    }
    flagged |= comma_plates

    data: dict[str, list[dict]] = defaultdict(list)
    for r in raw:
        p = r["plate"]
        data[p].append(
            {
                "well": r["well"],
                "content": r["content"].strip().upper(),
                "var": variant_id(r["content"]),
                "conc": parse(r["conc"], p in comma_plates),
                "signal": parse(r["signal"], p in comma_plates),
            }
        )

    top = {
        p: max(w["conc"] for w in rows if isinstance(w["conc"], float)) for p, rows in data.items()
    }
    ref_top = float(np.median(list(top.values())))
    scale: dict[str, float] = {}
    for p, t in top.items():
        k = round(np.log10(ref_top / t))
        scale[p] = 10.0**k
        if k != 0:
            flagged.add(p)

    estimates: dict[str, list[float]] = defaultdict(list)
    for p, rows in data.items():
        if any(w["signal"] == "sat" for w in rows):
            flagged.add(p)
            continue
        pos_label, neg_label = "CTRL_POS", "CTRL_NEG"
        pos = [
            w["signal"]
            for w in rows
            if w["content"] == pos_label and isinstance(w["signal"], float)
        ]
        neg = [
            w["signal"]
            for w in rows
            if w["content"] == neg_label and isinstance(w["signal"], float)
        ]
        if np.median(pos) < np.median(neg):
            pos, neg = neg, pos
            flagged.add(p)
        hi, lo = float(np.median(pos)), float(np.median(neg))
        by_var: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for w in rows:
            if w["var"] and isinstance(w["signal"], float) and isinstance(w["conc"], float):
                by_var[w["var"]].append(
                    (w["conc"] * scale[p], 100.0 * (w["signal"] - lo) / (hi - lo))
                )
        for v, pts in by_var.items():
            arr = np.array(pts)
            estimates[v].append(fit_log_ic50(arr[:, 0], arr[:, 1]))

    with (outdir / "potency.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "log10_IC50_M"])
        for v in sorted(estimates):
            w.writerow([v, f"{np.mean(estimates[v]) - 9.0:.4f}"])  # nM -> M
    (outdir / "report.json").write_text(
        json.dumps({"flagged_plates": sorted(flagged)}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
