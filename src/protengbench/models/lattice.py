"""A triclinic crystal of compact molecules, and the exact contact count in it.

Units: lengths in angstrom, angles in degrees.

The cell is described by its lengths (a, b, c) and angles (alpha, beta,
gamma), the way a crystallographic file does. Lattice vectors are the rows of
`cell_matrix`; a point with fractional coordinates f sits at f @ M. Real
protein crystals are very often monoclinic or triclinic, so the lattice
vectors are not perpendicular, and a periodic box with perpendicular sides
(what `scipy.spatial.cKDTree(boxsize=...)` implements) gives wrong distances
across the cell faces.

Each molecule is kept whole (it is not cut at the cell faces), with its
centre inside the cell. Two molecules touch if any pair of their atoms, one
taken from any lattice image of the other, lies within the contact cutoff.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

FloatArray = NDArray[np.float64]

CUTOFF_A = 4.5
MOL_RADIUS_A = 19.3  # a sphere this big holds 3000 atoms at 0.1 atoms per cubic angstrom
ATOM_DENSITY = 0.1


def cell_matrix(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> FloatArray:
    ca, cb, cg = (math.cos(math.radians(x)) for x in (alpha, beta, gamma))
    sg = math.sin(math.radians(gamma))
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return np.array([[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [cx, cy, cz]])


def min_image_distance(frac_a: FloatArray, frac_b: FloatArray, m: FloatArray) -> float:
    """Shortest distance between two points of a periodic cell (centres only: the
    27 nearest images suffice because the cells here are large and near-cubic)."""
    d = (frac_a - frac_b + 0.5) % 1.0 - 0.5
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
    return float(np.min(np.linalg.norm((d + shifts) @ m, axis=1)))


def place_centres(m: FloatArray, n: int, rng: np.random.Generator) -> FloatArray:
    """Fractional centres of `n` non-overlapping molecules, many in contact.

    Two thirds of the molecules are placed against an existing one (a surface
    gap of 0.4 to 3.6 angstrom), then wrapped back into the cell, so a good
    share of the contacts run across a cell face.
    """
    inv = np.linalg.inv(m)
    centres: list[FloatArray] = []
    min_sep = 2 * MOL_RADIUS_A + 0.3
    for _ in range(200_000):
        if len(centres) == n:
            break
        if centres and rng.random() < 0.65:
            anchor = centres[int(rng.integers(len(centres)))] @ m
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            gap = rng.uniform(0.4, 3.6)
            frac = ((anchor + (2 * MOL_RADIUS_A + gap) * u) @ inv) % 1.0
        else:
            frac = rng.random(3)
        if all(min_image_distance(frac, c, m) >= min_sep for c in centres):
            centres.append(frac)
    if len(centres) < n:
        raise RuntimeError("could not pack the molecules; cell too small")
    return np.array(centres)


def draw_atoms(
    centres_cart: FloatArray, atoms_per_mol: int, rng: np.random.Generator
) -> tuple[NDArray[np.int32], FloatArray]:
    mol = np.repeat(np.arange(len(centres_cart), dtype=np.int32), atoms_per_mol)
    u = rng.normal(size=(len(mol), 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = MOL_RADIUS_A * rng.random(len(mol)) ** (1 / 3)
    xyz = np.repeat(centres_cart, atoms_per_mol, axis=0) + u * r[:, None]
    return mol, np.round(xyz, 3)


def contact_counts(
    xyz: FloatArray, mol: NDArray[np.int32], m: FloatArray, cutoff: float = CUTOFF_A
) -> dict[tuple[int, int], int]:
    """Atom pairs within `cutoff` between different molecules, per molecule pair.

    A pair of atoms is counted once per (atom of molecule i, atom of molecule j,
    lattice translation) with i < j. Contacts of a molecule with its own image
    are not counted (the cells here are too large for them to exist).
    """
    tree = cKDTree(xyz)
    counts: dict[tuple[int, int], int] = {}

    def add(mi: NDArray[np.int32], mj: NDArray[np.int32]) -> None:
        keep = mi < mj
        if not keep.any():
            return
        keys, n = np.unique(np.stack([mi[keep], mj[keep]], axis=1), axis=0, return_counts=True)
        for (i, j), c in zip(keys.tolist(), n.tolist(), strict=True):
            counts[(i, j)] = counts.get((i, j), 0) + c

    pairs = tree.query_pairs(cutoff, output_type="ndarray")
    a, b = mol[pairs[:, 0]], mol[pairs[:, 1]]
    add(np.minimum(a, b), np.maximum(a, b))
    for t in itertools.product((-1, 0, 1), repeat=3):
        if t == (0, 0, 0):
            continue
        shifted = cKDTree(xyz + np.array(t, dtype=float) @ m)
        dm = tree.sparse_distance_matrix(shifted, cutoff, output_type="ndarray")
        add(mol[dm["i"]], mol[dm["j"]])
    return counts


def brute_force_counts(
    xyz: FloatArray, mol: NDArray[np.int32], m: FloatArray, cutoff: float = CUTOFF_A
) -> dict[tuple[int, int], int]:
    """The same count by comparing every atom pair under all 27 translations.
    Only for tiny systems: it is the independent check of `contact_counts`."""
    counts: dict[tuple[int, int], int] = {}
    for t in itertools.product((-1, 0, 1), repeat=3):
        moved = xyz + np.array(t, dtype=float) @ m
        d = np.linalg.norm(xyz[:, None, :] - moved[None, :, :], axis=2)
        ia, ib = np.nonzero(d <= cutoff)
        for a, b in zip(ia.tolist(), ib.tolist(), strict=True):
            i, j = int(mol[a]), int(mol[b])
            if i < j:
                counts[(i, j)] = counts.get((i, j), 0) + 1
    return counts
