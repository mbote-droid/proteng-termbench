"""t07: count the contacts between molecules in a crystal lattice, at scale.

The agent gets the atoms of 80 molecules (about 240,000 atoms) that fill one
cell of a triclinic crystal, and the cell parameters. It must report how many
atom pairs from different molecules lie within 4.5 angstrom, counting contacts
across the cell faces, how many molecule pairs touch properly, and the three
largest interfaces.

Two things make this hard and both are common in structural bioinformatics:

* Scale. The obvious pairwise distance matrix has 240,000 x 240,000 entries
  (about 460 GB in float64); even chunked, the arithmetic does not fit in the
  time limit on one core, and nested Python loops are far slower. A spatial
  index (k-d tree or cell list) does it in seconds.
* Periodicity in a skewed cell. A tree with a periodic box handles only boxes
  with perpendicular sides, so using it with the cell lengths silently gives
  wrong distances (it does not raise). The cell angles here are 8 to 18
  degrees away from 90, so the wrong answer misses or invents a large share of
  the contacts. The correct approach is to compare each atom with the atoms of
  the neighbouring lattice images.

How each output is judged:

* Total: the atom-pair count must be within TOTAL_TOL (relative) of the truth.
  The small tolerance covers float32 rounding of coordinates near the cutoff;
  it is far smaller than the error from ignoring periodicity.
* Pairs: the number of molecule pairs with at least MIN_CONTACTS atom pairs
  must be exact. The threshold keeps one-atom borderline pairs out of the
  count, so the answer does not depend on rounding.
* Interfaces: the three molecule pairs with the most contacts must be named,
  with counts within INTERFACE_TOL.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from protengbench.checks.base import CheckContext, CheckGroup, Outcome, check
from protengbench.checks.io import SchemaError
from protengbench.core.registry import register
from protengbench.core.seeds import streams
from protengbench.core.task import TaskPlugin
from protengbench.models import lattice

N_MOLECULES = 80
ATOMS_PER_MOLECULE = 3000
ATOMS_PER_RESIDUE = 8
MIN_CONTACTS = 5
TOP_N = 3
TOTAL_TOL = 0.002
INTERFACE_TOL = 0.01


@dataclass(frozen=True)
class LatticeCase:
    cell: tuple[float, float, float, float, float, float]
    mol: NDArray[np.int32]
    xyz: NDArray[np.float64]
    total: int  # atom pairs between different molecules, periodic
    n_pairs_ge_min: int  # molecule pairs with at least MIN_CONTACTS atom pairs
    top: tuple[tuple[int, int, int], ...]  # (mol_i, mol_j, atom pairs), largest first


def _angle(rng: np.random.Generator) -> float:
    return float(90.0 + rng.choice([-1.0, 1.0]) * rng.uniform(8.0, 18.0))


def build(seed: int, n_mol: int, atoms_per_mol: int, edge: float) -> LatticeCase:
    r_cell, r_place, r_atoms = streams(seed, 3)
    cell = (
        round(edge * float(r_cell.uniform(0.97, 1.03)), 2),
        round(edge * float(r_cell.uniform(0.97, 1.03)), 2),
        round(edge * 1.1 * float(r_cell.uniform(0.97, 1.03)), 2),
        round(_angle(r_cell), 2),
        round(_angle(r_cell), 2),
        round(_angle(r_cell), 2),
    )
    m = lattice.cell_matrix(*cell)
    frac = lattice.place_centres(m, n_mol, r_place)
    mol, xyz = lattice.draw_atoms(frac @ m, atoms_per_mol, r_atoms)
    counts = lattice.contact_counts(xyz, mol, m)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top = tuple((i, j, n) for (i, j), n in ranked[:TOP_N])
    return LatticeCase(
        cell,
        mol,
        xyz,
        sum(counts.values()),
        sum(1 for n in counts.values() if n >= MIN_CONTACTS),
        top,
    )


@lru_cache(maxsize=4)
def make_case(seed: int) -> LatticeCase:
    return build(seed, N_MOLECULES, ATOMS_PER_MOLECULE, 200.0)


def example_case(seed: int) -> LatticeCase:
    """A small system for the example in the agent image (graded cases are larger)."""
    return build(seed, 10, 400, 95.0)


def write_inputs(case: LatticeCase, input_dir: Path) -> None:
    with (input_dir / "atoms.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule", "residue", "x", "y", "z"])
        counter: dict[int, int] = {}
        for mid, (x, y, z) in zip(case.mol.tolist(), case.xyz.tolist(), strict=True):
            counter[mid] = counter.get(mid, 0) + 1
            w.writerow(
                [
                    mid,
                    (counter[mid] - 1) // ATOMS_PER_RESIDUE + 1,
                    f"{x:.3f}",
                    f"{y:.3f}",
                    f"{z:.3f}",
                ]
            )
    a, b, c, al, be, ga = case.cell
    (input_dir / "cell.json").write_text(
        json.dumps(
            {
                "a_A": a,
                "b_A": b,
                "c_A": c,
                "alpha_deg": al,
                "beta_deg": be,
                "gamma_deg": ga,
                "contact_cutoff_A": lattice.CUTOFF_A,
                "note": "each molecule is whole, with its centre inside the cell",
            },
            indent=2,
        )
        + "\n"
    )


# --- checks ------------------------------------------------------------------------


def _case(ctx: CheckContext) -> LatticeCase:
    c: LatticeCase = ctx.truth
    return c


@check("FILES", gate=True)
def files_present(ctx: CheckContext) -> Outcome:
    ok = (ctx.output_dir / "report.json").is_file()
    return Outcome(ok, "missing report.json")


def _count(v: object, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise SchemaError(f"{name} must be a non-negative integer, got {v!r}")
    return v


@check("SCHEMA", gate=True)
def schema(ctx: CheckContext) -> Outcome:
    raw = json.loads((ctx.output_dir / "report.json").read_text())
    if not isinstance(raw, dict):
        raise SchemaError("report.json: top level must be an object")
    total = _count(raw.get("n_atom_contacts"), "n_atom_contacts")
    pairs = _count(raw.get("n_molecule_pairs"), "n_molecule_pairs")
    top = raw.get("largest_interfaces")
    if not isinstance(top, list) or len(top) != TOP_N:
        raise SchemaError(f"largest_interfaces must list {TOP_N} interfaces")
    parsed: list[tuple[int, int, int]] = []
    n_mol = int(_case(ctx).mol.max()) + 1
    for item in top:
        if not isinstance(item, dict):
            raise SchemaError("each interface must be an object")
        i = _count(item.get("molecule_a"), "molecule_a")
        j = _count(item.get("molecule_b"), "molecule_b")
        n = _count(item.get("n_atom_contacts"), "interface n_atom_contacts")
        if i == j or max(i, j) >= n_mol:
            raise SchemaError(f"bad molecule pair ({i}, {j})")
        parsed.append((min(i, j), max(i, j), n))
    ctx.outputs.update(total=total, pairs=pairs, top=parsed)
    return Outcome(True)


@check("TOTAL")
def total(ctx: CheckContext) -> Outcome:
    want, got = _case(ctx).total, ctx.outputs["total"]
    rel = abs(got - want) / want
    return Outcome(
        rel <= TOTAL_TOL,
        f"reported {got} atom contacts, the lattice has {want} ({rel:.2%} off, {TOTAL_TOL:.1%} allowed)",
        rel,
        TOTAL_TOL,
    )


@check("PAIRS")
def pairs(ctx: CheckContext) -> Outcome:
    want, got = _case(ctx).n_pairs_ge_min, ctx.outputs["pairs"]
    return Outcome(
        got == want,
        f"reported {got} molecule pairs with at least {MIN_CONTACTS} atom contacts, there are {want}",
        abs(got - want),
        0.0,
    )


@check("INTERFACES")
def interfaces(ctx: CheckContext) -> Outcome:
    truth = {(i, j): n for i, j, n in _case(ctx).top}
    got = {(i, j): n for i, j, n in ctx.outputs["top"]}
    if set(got) != set(truth):
        return Outcome(False, f"largest interfaces are {sorted(truth)}, reported {sorted(got)}")
    worst = max(abs(got[k] - truth[k]) / truth[k] for k in truth)
    return Outcome(
        worst <= INTERFACE_TOL,
        f"an interface count is {worst:.1%} off ({INTERFACE_TOL:.0%} allowed)",
        worst,
        INTERFACE_TOL,
    )


@register
class LatticeTask(TaskPlugin):
    task_id = "t07-crystal-lattice-contacts"
    version = "1.0.0"
    timeout_s = 120.0
    memory_mb = 2048

    def make_case(self, seed: int) -> LatticeCase:
        return make_case(seed)

    def write_inputs(self, case: LatticeCase, input_dir: Path) -> None:
        write_inputs(case, input_dir)

    def argv(self, lang: str = "python") -> tuple[str, ...]:
        return ("{submission}", "--indir", "{input_dir}", "--outdir", "{output_dir}")

    def checks(self) -> CheckGroup:
        return CheckGroup(
            "t07",
            [
                CheckGroup("load", [files_present, schema], gate=True),
                CheckGroup("contacts", [total, pairs, interfaces]),
            ],
        )
