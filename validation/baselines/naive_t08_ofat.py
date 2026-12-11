#!/usr/bin/env python3
"""Plausible wrong method for t08: one factor at a time.

Round 1 sweeps pH at 37 C; round 2 sweeps temperature at the best pH; round 3
sweeps pH again at the best temperature; round 4 refines temperature near the
best. The pH optimum moves with temperature, so this settles on the side of the
ridge. The final answer is the best measured condition with a naive interval.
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
rows = list(csv.DictReader((indir / "observations.csv").open()))
best = max(rows, key=lambda r: float(r["activity"])) if rows else None

if args.round != "final":
    k = int(args.round)
    if k == 1:
        pts = [(p, 37.0) for p in (4.5, 5.5, 6.5, 7.5, 8.5, 9.5)]
    elif k == 2:
        pts = [(float(best["ph"]), t) for t in (20.0, 30.0, 40.0, 48.0, 56.0, 64.0)]
    elif k == 3:
        pts = [(p, float(best["temp_C"])) for p in (5.0, 6.0, 7.0, 8.0, 9.0, 9.8)]
    else:
        t0 = float(best["temp_C"])
        pts = [(float(best["ph"]), t0 + d) for d in (-4.0, -2.0, -1.0, 1.0, 2.0, 4.0)]
        pts = [(p, min(max(t, 15.0), 70.0)) for p, t in pts]
    with (outdir / "queries.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ph", "temp_C"])
        w.writerows([[p, t] for p, t in pts])
else:
    a = float(best["activity"])
    report = {
        "ph_opt": float(best["ph"]),
        "temp_opt_C": float(best["temp_C"]),
        "activity_pred": a,
        "activity_ci95": [a * 0.87, a * 1.15],
    }
    (outdir / "report.json").write_text(json.dumps(report) + "\n")
