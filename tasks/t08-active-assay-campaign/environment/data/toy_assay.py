#!/usr/bin/env python3
"""Run a campaign script through the t08 protocol against a toy function.

    python toy_assay.py /app/campaign.py

The toy surface is a smooth bump, NOT the real assay: it only lets you check
that your script follows the protocol (files, ranges, rounds).
"""

import csv
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

script = sys.argv[1]
d = Path(tempfile.mkdtemp())
(d / "in").mkdir()
(d / "in/conditions.json").write_text(
    json.dumps(
        {"ph_range": [4, 10], "temp_C_range": [15, 70], "rounds": 4, "experiments_per_round": 6}
    )
)
(d / "in/observations.csv").write_text("round,ph,temp_C,activity\n")
rng = random.Random(1)


def toy(ph: float, t: float) -> float:
    return (
        100
        * math.exp(-(((ph - 7.2) / 1.4) ** 2) - ((t - 44) / 11) ** 2)
        * math.exp(rng.gauss(0, 0.1))
    )


def run(arg: str, out: Path) -> None:
    subprocess.run(
        [sys.executable, script, "--indir", str(d / "in"), "--outdir", str(out), "--round", arg],
        check=True,
        timeout=90,
    )


for k in range(1, 5):
    out = d / f"round{k}"
    run(str(k), out)
    with (out / "queries.csv").open() as fh, (d / "in/observations.csv").open("a") as obs:
        rows = list(csv.DictReader(fh))
        assert 1 <= len(rows) <= 6, f"round {k}: {len(rows)} experiments"
        for r in rows:
            ph, t = float(r["ph"]), float(r["temp_C"])
            assert 4 <= ph <= 10 and 15 <= t <= 70, f"round {k}: ({ph}, {t}) out of range"
            obs.write(f"{k},{ph},{t},{toy(ph, t):.4f}\n")
out = d / "final"
run("final", out)
print((out / "report.json").read_text())
