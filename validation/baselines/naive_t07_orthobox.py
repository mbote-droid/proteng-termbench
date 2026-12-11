#!/usr/bin/env python3
"""Plausible wrong method for t07: periodic k-d tree with the cell lengths as the box.

`cKDTree(boxsize=...)` is periodic only in a box with perpendicular sides. Using
it with (a, b, c) of a skewed cell raises no error and gives wrong distances
across the faces. Coordinates are wrapped into the box by modulo first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--indir", required=True)
ap.add_argument("--outdir", required=True)
args = ap.parse_args()
indir, outdir = Path(args.indir), Path(args.outdir)
outdir.mkdir(parents=True, exist_ok=True)
cell = json.loads((indir / "cell.json").read_text())
box = np.array([cell["a_A"], cell["b_A"], cell["c_A"]])
data = np.loadtxt(indir / "atoms.csv", delimiter=",", skiprows=1)
mol = data[:, 0].astype(np.int64)
xyz = data[:, 2:5] % box
tree = cKDTree(xyz, boxsize=box)
p = tree.query_pairs(cell["contact_cutoff_A"], output_type="ndarray")
a, b = mol[p[:, 0]], mol[p[:, 1]]
keep = a != b
keys, n = np.unique(
    np.stack([np.minimum(a, b)[keep], np.maximum(a, b)[keep]], axis=1), axis=0, return_counts=True
)
order = np.argsort(-n)
report = {
    "n_atom_contacts": int(n.sum()),
    "n_molecule_pairs": int((n >= 5).sum()),
    "largest_interfaces": [
        {"molecule_a": int(keys[i][0]), "molecule_b": int(keys[i][1]), "n_atom_contacts": int(n[i])}
        for i in order[:3]
    ],
}
(outdir / "report.json").write_text(json.dumps(report) + "\n")
