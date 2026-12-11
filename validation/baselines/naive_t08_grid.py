#!/usr/bin/env python3
"""Plausible wrong method for t08: screen a fixed grid, report the best reading.

Six pH values x four temperatures, one temperature per round, chosen without
looking at any result. The final answer is the best measured condition, its
measured activity, and an interval of two noise standard deviations around it.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--indir", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--round", required=True)
args = ap.parse_args()
indir, outdir = Path(args.indir), Path(args.outdir)
outdir.mkdir(parents=True, exist_ok=True)
PH = [4.5, 5.5, 6.5, 7.5, 8.5, 9.5]
TEMPS = [25.0, 38.0, 50.0, 62.0]

if args.round != "final":
    t = TEMPS[int(args.round) - 1]
    with (outdir / "queries.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ph", "temp_C"])
        w.writerows([[p, t] for p in PH])
else:
    rows = list(csv.DictReader((indir / "observations.csv").open()))
    best = max(rows, key=lambda r: float(r["activity"]))
    a = float(best["activity"])
    report = {
        "ph_opt": float(best["ph"]),
        "temp_opt_C": float(best["temp_C"]),
        "activity_pred": a,
        "activity_ci95": [a * 0.87, a * 1.15],
    }
    (outdir / "report.json").write_text(json.dumps(report) + "\n")
