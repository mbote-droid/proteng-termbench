#!/usr/bin/env python3
"""Reference solution for t07: contacts between molecules in a triclinic crystal.

A k-d tree finds the pairs inside the cell; for each of the 26 neighbouring
lattice translations a second tree of the shifted atoms is compared with the
first, which handles the skewed cell exactly. Only atoms near a cell face can
match across a translation, so these queries are cheap.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

MIN_CONTACTS = 5


def cell_matrix(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    ca, cb, cg = (math.cos(math.radians(x)) for x in (alpha, beta, gamma))
    sg = math.sin(math.radians(gamma))
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz = math.sqrt(c * c - cx * cx - cy * cy)
    return np.array([[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [cx, cy, cz]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    indir, outdir = Path(args.indir), Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cell = json.loads((indir / "cell.json").read_text())
    m = cell_matrix(
        cell["a_A"],
        cell["b_A"],
        cell["c_A"],
        cell["alpha_deg"],
        cell["beta_deg"],
        cell["gamma_deg"],
    )
    cutoff = float(cell["contact_cutoff_A"])
    data = np.loadtxt(indir / "atoms.csv", delimiter=",", skiprows=1)
    mol = data[:, 0].astype(np.int64)
    xyz = np.ascontiguousarray(data[:, 2:5])

    tree = cKDTree(xyz)
    counts: dict[tuple[int, int], int] = {}

    def add(mi: np.ndarray, mj: np.ndarray) -> None:
        keep = mi < mj
        if keep.any():
            keys, n = np.unique(np.stack([mi[keep], mj[keep]], axis=1), axis=0, return_counts=True)
            for (i, j), c in zip(keys.tolist(), n.tolist(), strict=True):
                counts[(i, j)] = counts.get((i, j), 0) + c

    pairs = tree.query_pairs(cutoff, output_type="ndarray")  # ndarray: a set of tuples is huge
    a, b = mol[pairs[:, 0]], mol[pairs[:, 1]]
    add(np.minimum(a, b), np.maximum(a, b))
    for t in itertools.product((-1, 0, 1), repeat=3):
        if t == (0, 0, 0):
            continue
        shifted = cKDTree(xyz + np.array(t, dtype=float) @ m)
        dm = tree.sparse_distance_matrix(shifted, cutoff, output_type="ndarray")
        add(mol[dm["i"]], mol[dm["j"]])

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    report = {
        "n_atom_contacts": int(sum(counts.values())),
        "n_molecule_pairs": int(sum(1 for n in counts.values() if n >= MIN_CONTACTS)),
        "largest_interfaces": [
            {"molecule_a": int(i), "molecule_b": int(j), "n_atom_contacts": int(n)}
            for (i, j), n in ranked[:3]
        ],
    }
    (outdir / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
