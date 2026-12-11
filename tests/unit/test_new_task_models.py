"""The planted truth of t07-t09 is correct, by an independent route where one exists."""

from __future__ import annotations

import numpy as np
import pytest

from protengbench.core.seeds import from_hex
from protengbench.models import lattice, ph_temp
from protengbench.tasks import t09_plates


def test_lattice_contacts_match_brute_force_on_a_small_skewed_cell() -> None:
    """The k-d tree count with lattice translations equals an all-pairs count over the
    same 27 translations. A small cell with big molecules puts many contacts across faces."""
    rng = np.random.default_rng(7)
    m = lattice.cell_matrix(52.0, 54.0, 56.0, 81.0, 98.0, 76.0)
    n_mol, atoms = 4, 60
    # molecules whose centres are as close as the packing check allows, in a cell this
    # small, so that contacts run across faces; the generator's radius is overridden
    centres = np.array([[0.1, 0.1, 0.1], [0.6, 0.15, 0.2], [0.2, 0.65, 0.7], [0.7, 0.7, 0.6]]) @ m
    mol = np.repeat(np.arange(n_mol, dtype=np.int32), atoms)
    u = rng.normal(size=(len(mol), 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    xyz = np.round(
        np.repeat(centres, atoms, axis=0) + u * (14.0 * rng.random(len(mol)) ** (1 / 3))[:, None], 3
    )
    fast = lattice.contact_counts(xyz, mol, m)
    slow = lattice.brute_force_counts(xyz, mol, m)
    assert slow, "the test system must contain contacts"
    assert fast == slow
    plain = lattice.brute_force_counts(xyz, mol, np.zeros((3, 3)))
    assert sum(plain.values()) < sum(slow.values()), "some contacts must run across the cell faces"


def test_cell_matrix_reproduces_lengths_and_angles() -> None:
    m = lattice.cell_matrix(50.0, 60.0, 70.0, 85.0, 100.0, 78.0)
    a, b, c = m
    assert [round(float(np.linalg.norm(v)), 6) for v in m] == [50.0, 60.0, 70.0]
    angle = lambda p, q: float(np.degrees(np.arccos(p @ q / np.linalg.norm(p) / np.linalg.norm(q))))  # noqa: E731
    assert angle(b, c) == pytest.approx(85.0) and angle(a, c) == pytest.approx(100.0)
    assert angle(a, b) == pytest.approx(78.0)


def test_t08_landscape_optimum_is_the_maximum_and_scaled_to_100() -> None:
    for seed in range(5):
        land, ph, temp, peak = ph_temp.draw_landscape(np.random.default_rng(seed))
        assert peak == 100.0 and float(land.activity(ph, temp)) == pytest.approx(100.0)
        gp, gt = np.meshgrid(
            np.linspace(*ph_temp.PH_RANGE, 121), np.linspace(*ph_temp.TEMP_RANGE, 111)
        )
        assert float(land.activity(gp, gt).max()) <= 100.0 + 1e-6
        assert ph_temp.PH_RANGE[0] < ph < ph_temp.PH_RANGE[1]


def test_t08_optimum_ph_depends_on_temperature() -> None:
    """The factors interact: the best pH at 25 C is not the best pH at 45 C."""
    shifts = []
    for seed in range(8):
        land, *_ = ph_temp.draw_landscape(np.random.default_rng(seed))
        phs = np.linspace(*ph_temp.PH_RANGE, 601)
        best = [float(phs[np.argmax(land.raw(phs, t))]) for t in (25.0, 45.0)]
        shifts.append(abs(best[0] - best[1]))
    assert min(shifts) > 0.1 and float(np.mean(shifts)) > 0.3


@pytest.mark.parametrize(
    "seed_hex", ["d82d2afa26afa1ecd6e8b116a48d2bf4", "199d9d3b0348fea0d8fe5f629fe16b99"]
)
def test_t09_every_variant_is_on_two_plates_and_three_faults_are_planted(seed_hex: str) -> None:
    case = t09_plates.make_case(from_hex(seed_hex))
    assert len(case.faults) == 3 and len({k for _, k in case.faults}) == 3
    assert len({p for p, _ in case.faults}) == 3
    per_variant: dict[str, set[str]] = {}
    for plate, _well, content, _conc, _sig in case.rows:
        digits = "".join(ch for ch in content if ch.isdigit())
        if digits:
            per_variant.setdefault(digits, set()).add(plate)
    assert len(per_variant) == 24 and all(len(p) == 2 for p in per_variant.values())


def test_t09_faults_are_visible_in_the_raw_text() -> None:
    seen = set()
    for hx in (
        "d82d2afa26afa1ecd6e8b116a48d2bf4",
        "199d9d3b0348fea0d8fe5f629fe16b99",
        "457c83f8d9155735e56a7f975b63dfb0",
        "e6c8b6ff030cbbbb438db1b250eee682",
        "45f1f9bdddc43532ca289bf1558b1d82",
    ):
        case = t09_plates.make_case(from_hex(hx))
        for plate, kind in case.faults:
            rows = [r for r in case.rows if r[0] == plate]
            if kind == "saturation":
                assert any(r[4] == "OVRFLW" for r in rows)
            if kind == "decimal_comma":
                assert any("," in r[4] for r in rows) and not any("." in r[4] for r in rows)
            if kind == "units":
                top = max(float(r[3]) for r in rows if r[3])
                assert top == 10.0
            if kind == "swapped_controls":
                pos = np.median([float(r[4]) for r in rows if r[2] == "CTRL_POS" and r[4]])
                neg = np.median([float(r[4]) for r in rows if r[2] == "CTRL_NEG" and r[4]])
                assert pos < neg
            seen.add(kind)
    assert seen == set(t09_plates.KINDS)
