"""Enzyme activity as a function of pH and temperature (t08's hidden assay).

Units: temperature in degrees C (T) and K, activity in arbitrary units scaled so
the best condition gives 100, energies in kJ/mol.

Three effects multiply:

* Arrhenius rise with temperature, exp(-Ea/R (1/T - 1/Tref)).
* Thermal inactivation, the native fraction 1 / (1 + exp((T - Tm) / w)). It is a
  cliff: a few degrees past the best temperature the enzyme is gone.
* A pH bell: the enzyme needs one group deprotonated (pKa1) and another
  protonated (pKa2),
      g = 1 / (1 + 10^(pKa1 - pH) + 10^(pH - pKa2)).
  Both pKa shift with temperature (linear, dpKa/dT), by different amounts, so
  the best pH moves as the temperature changes: the two factors interact and
  the optimum lies on a tilted ridge. Optimising one factor at a time, then
  the other, does not find it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

R_KJ = 8.314e-3
T_REF_K = 310.15
PH_RANGE = (4.0, 10.0)
TEMP_RANGE = (15.0, 70.0)
NOISE_SD = 0.10  # lognormal, multiplicative

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Landscape:
    ea: float
    tm: float
    width: float
    pka1: float
    dpka1: float
    pka2: float
    dpka2: float
    scale: float  # makes the maximum exactly 100

    def raw(self, ph: FloatArray | float, temp: FloatArray | float) -> FloatArray:
        ph = np.asarray(ph, dtype=float)
        temp = np.asarray(temp, dtype=float)
        tk = temp + 273.15
        arrhenius = np.exp(-self.ea / R_KJ * (1.0 / tk - 1.0 / T_REF_K))
        native = 1.0 / (1.0 + np.exp((temp - self.tm) / self.width))
        k1 = self.pka1 + self.dpka1 * (temp - 37.0)
        k2 = self.pka2 + self.dpka2 * (temp - 37.0)
        bell = 1.0 / (1.0 + 10.0 ** (k1 - ph) + 10.0 ** (ph - k2))
        return np.asarray(arrhenius * native * bell)

    def activity(self, ph: FloatArray | float, temp: FloatArray | float) -> FloatArray:
        return np.asarray(self.scale * self.raw(ph, temp))


def draw_landscape(rng: np.random.Generator) -> tuple[Landscape, float, float, float]:
    """A random landscape, and its true optimum (pH, temperature, activity=100)."""
    pka1 = float(rng.uniform(5.2, 6.4))
    proto = Landscape(
        ea=float(rng.uniform(45.0, 75.0)),
        tm=float(rng.uniform(46.0, 58.0)),
        width=float(rng.uniform(2.6, 4.0)),
        pka1=pka1,
        dpka1=float(rng.uniform(-0.020, 0.010)),
        pka2=pka1 + float(rng.uniform(1.6, 2.4)),
        dpka2=float(rng.uniform(-0.060, -0.030)),
        scale=1.0,
    )
    gp, gt = np.meshgrid(np.linspace(*PH_RANGE, 601), np.linspace(*TEMP_RANGE, 551), indexing="ij")
    grid = proto.raw(gp, gt)
    i, j = np.unravel_index(int(np.argmax(grid)), grid.shape)
    res = minimize(
        lambda x: -float(proto.raw(x[0], x[1])),
        x0=[gp[i, j], gt[i, j]],
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-12},
    )
    ph_opt, t_opt = float(res.x[0]), float(res.x[1])
    peak = float(proto.raw(ph_opt, t_opt))
    land = Landscape(**{**proto.__dict__, "scale": 100.0 / peak})
    return land, ph_opt, t_opt, 100.0
