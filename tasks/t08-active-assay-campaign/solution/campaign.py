#!/usr/bin/env python3
"""Reference solution for t08: Bayesian batch optimisation of assay conditions.

Rounds 1..4: fit a Gaussian process to log(activity) (so noise is additive and
roughly constant, and the thermal cliff is a steep slope instead of a jump) and
pick the six next conditions: the posterior-mean maximum, plus five Thompson
samples (one posterior draw each, taken at its own maximum). Round 1 has no data and uses a
space-filling design. Final: report the conditions that maximise a mildly
cautious posterior (mean minus half a standard deviation, which steers away
from the cliff edge), the posterior mean activity there, and a 95 % interval
for the latent activity widened by the observed noise level.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

BATCH = 6


def load(indir: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    cond = json.loads((indir / "conditions.json").read_text())
    rows = list(csv.DictReader((indir / "observations.csv").open()))
    x = np.array([[float(r["ph"]), float(r["temp_C"])] for r in rows]).reshape(-1, 2)
    y = np.array([float(r["activity"]) for r in rows])
    return cond, x, y


def scale(x: np.ndarray, cond: dict) -> np.ndarray:
    lo = np.array([cond["ph_range"][0], cond["temp_C_range"][0]])
    hi = np.array([cond["ph_range"][1], cond["temp_C_range"][1]])
    return (x - lo) / (hi - lo)


def unscale(u: np.ndarray, cond: dict) -> np.ndarray:
    lo = np.array([cond["ph_range"][0], cond["temp_C_range"][0]])
    hi = np.array([cond["ph_range"][1], cond["temp_C_range"][1]])
    return lo + u * (hi - lo)


def fit(u: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
    kernel = ConstantKernel(1.0, (0.05, 20.0)) * Matern(
        length_scale=[0.25, 0.25], length_scale_bounds=(0.05, 3.0), nu=2.5
    ) + WhiteKernel(0.005, (1e-4, 0.05))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=3, random_state=0)
    gp.fit(u, np.log(np.maximum(y, 1e-6)))
    return gp


def candidates() -> np.ndarray:
    g1, g2 = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 38), indexing="ij")
    return np.column_stack([g1.ravel(), g2.ravel()])


def space_filling(n: int) -> np.ndarray:
    # a 3 x 2 Latin-style layout that spans both factors
    ph = (np.array([0, 1, 2, 3, 4, 5]) + 0.5) / 6
    temp = (np.array([2, 5, 0, 3, 1, 4]) + 0.5) / 6
    return np.column_stack([ph, temp])[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--round", required=True)
    args = ap.parse_args()
    indir, outdir = Path(args.indir), Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cond, x, y = load(indir)
    cand = candidates()

    if args.round != "final":
        if len(y) == 0:
            pick = space_filling(BATCH)
        else:
            gp = fit(scale(x, cond), y)
            draws = gp.sample_y(cand, n_samples=BATCH, random_state=int(args.round))
            mean = gp.predict(cand)
            chosen = [int(np.argmax(mean))]  # one exploiting experiment per round
            for k in range(BATCH - 1):
                order = np.argsort(-draws[:, k])
                chosen.append(next(int(i) for i in order if int(i) not in chosen))
            pick = cand[chosen]
        pts = unscale(pick, cond)
        with (outdir / "queries.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["ph", "temp_C"])
            w.writerows([[f"{a:.4f}", f"{b:.4f}"] for a, b in pts])
        return

    gp = fit(scale(x, cond), y)
    mean, sd = gp.predict(cand, return_std=True)
    best = int(np.argmax(mean - 0.5 * sd))
    ph, temp = unscale(cand[best : best + 1], cond)[0]
    m, s = float(mean[best]), float(sd[best])
    # the GP's sd is for the latent log-activity; add the fitted noise so the
    # interval is wide enough for a model that is smoother than the real cliff
    noise = float(
        np.sqrt(max(gp.kernel_.k2.noise_level * np.var(np.log(np.maximum(y, 1e-6))), 0.0))
    )
    half = 1.96 * float(np.hypot(s, 0.5 * noise))
    report = {
        "ph_opt": float(ph),
        "temp_opt_C": float(temp),
        "activity_pred": float(np.exp(m)),
        "activity_ci95": [float(np.exp(m - half)), float(np.exp(m + half))],
    }
    (outdir / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
