"""
Bickley jet flow — a canonical 2-D meandering jet for LCS benchmarks.

The Bickley jet consists of a zonal jet (sech² profile) perturbed by three
Rossby-wave-like travelling modes.  It is the standard benchmark described
in [1]_ and used in the comprehensive LCS comparison of [2]_.

Streamfunction
--------------
.. math::

    \\psi(x, y, t) = -U_0 L \\tanh\\!\\left(\\frac{y}{L}\\right)
        + U_0 L \\,\\text{sech}^2\\!\\left(\\frac{y}{L}\\right)
          \\sum_{n=1}^{3} A_n \\cos\\!\\bigl(k_n (x - c_n\\,t)\\bigr)

Velocity components are obtained as :math:`u = -\\partial_y \\psi`,
:math:`v = \\partial_x \\psi`.

Default parameters follow Hadjighasem *et al.* (2017) [2]_.

References
----------
.. [1] Rypina, I. I., Brown, M. G., Beron-Vera, F. J., Koçak, H.,
       Olascoaga, M. J., & Udovydchenkov, I. A. (2007). *On the
       Lagrangian dynamics of atmospheric zonal jets and the permeability
       of the Stratospheric Polar Vortex*. J. Atmos. Sci., 64(10),
       3595–3610.

.. [2] Hadjighasem, A., Farazmand, M., Blazevski, D., Froyland, G., &
       Haller, G. (2017). *A critical comparison of Lagrangian methods
       for coherent structure detection*. Chaos, 27(5), 053104.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import sympy as sym

from lgr.flows.base import FlowBase
from lgr.flows.registry import register_flow

# ---------------------------------------------------------------------------
# Default dimensional parameters (Hadjighasem et al. 2017, Table I)
# ---------------------------------------------------------------------------

BICKLEY_JET_DEFAULTS: Dict[str, Any] = {
    "U0": 62.66,                 # m/s   — maximum jet velocity
    "L": 1.77e6,                 # m     — jet half-width
    "r0": 6.371e6,               # m     — Earth's radius
    "c": [0.1446, 0.205, 0.461], # c_n / U0 — phase-speed ratios
    "A": [0.0075, 0.15, 0.3],    # amplitudes of the three Rossby modes
}

BICKLEY_JET_DOMAIN: Dict[str, Any] = {
    "description": "x in [0, Lx], y in [-Ly, Ly]  (zonal x meridional)",
    "periodic": [True, False],
}


def _bickley_domain_extents(
    U0: float, L: float, r0: float, **_kw: Any
) -> tuple[float, float]:
    """Compute zonal wavelength Lx and a sensible meridional half-extent Ly."""
    k1 = 2.0 / r0
    Lx = 2.0 * np.pi / k1          # one full zonal wavelength
    Ly = 3.0 * L                    # approx 3 half-widths each side
    return Lx, Ly


@register_flow
class BickleyJet(FlowBase):
    """Periodically perturbed Bickley jet (2-D).

    Parameters
    ----------
    parameters : dict, optional
        Overrides for the keys in :data:`BICKLEY_JET_DEFAULTS`.
    include_gradient : bool
        If ``True`` (default), pre-compute the analytical velocity-gradient
        tensor using SymPy.
    nondimensional : bool
        If ``True``, work in units where *L* = 1, *U0* = 1.  The *c* and
        *k* values are rescaled accordingly.  Default is ``False``
        (dimensional, SI units).

    Examples
    --------
    >>> from lgr.flows import BickleyJet
    >>> jet = BickleyJet()
    >>> v = jet.velocity(np.array([0.0, 0.0]), t=0.0)
    >>> v.shape
    (2,)
    """

    _name = "bickley_jet"

    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        include_gradient: bool = True,
        nondimensional: bool = False,
    ) -> None:
        params = {**BICKLEY_JET_DEFAULTS, **(parameters or {})}
        super().__init__(parameters=params)

        U0 = float(params["U0"])
        L = float(params["L"])
        r0 = float(params["r0"])
        c_ratios = list(params["c"])  # c_n / U0
        A_list = list(params["A"])

        # Wave-numbers  k_n = 2n / r0
        k_vals = [2.0 * (n + 1) / r0 for n in range(3)]
        # Phase speeds
        c_vals = [c_ratios[n] * U0 for n in range(3)]

        # If nondimensional, rescale so L=1, U0=1
        if nondimensional:
            k_vals = [k * L for k in k_vals]
            c_vals = [c / U0 for c in c_vals]
            L = 1.0
            U0 = 1.0

        self._nondimensional = nondimensional

        # Compute domain extents for convenience
        Lx = 2.0 * np.pi / k_vals[0]
        Ly = 3.0 * L
        self._domain_extents = {"Lx": Lx, "Ly": Ly}

        # --- Build symbolic expressions --------------------------------
        x, y, t = sym.symbols("x y t")
        xs = (x, y)

        sech_sq = 1 / sym.cosh(y / L) ** 2
        tanh_y = sym.tanh(y / L)

        psi = -U0 * L * tanh_y
        for n in range(3):
            psi += U0 * L * sech_sq * A_list[n] * sym.cos(
                k_vals[n] * (x - c_vals[n] * t)
            )

        u_sym = -sym.diff(psi, y)
        v_sym = sym.diff(psi, x)

        U = [u_sym, v_sym]
        self._velocity_func = sym.lambdify([xs, t], U, modules="numpy")

        # --- Analytical gradient (if requested) ------------------------
        if include_gradient:
            grad = [
                [sym.diff(u_sym, x), sym.diff(u_sym, y)],
                [sym.diff(v_sym, x), sym.diff(v_sym, y)],
            ]
            self._gradient_func = sym.lambdify([xs, t], grad, modules="numpy")
        else:
            self._gradient_func = None

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return 2

    @property
    def domain(self) -> dict[str, Any]:
        Lx = float(self._domain_extents["Lx"])
        Ly = float(self._domain_extents["Ly"])
        return {
            **BICKLEY_JET_DOMAIN,
            "domain": [[0.0, Lx], [-Ly, Ly]],
            "extents": self._domain_extents,
        }

    def velocity(self, state: np.ndarray, t: float) -> np.ndarray:
        return np.asarray(self._velocity_func(state, t), dtype=np.float64)

    def gradient(self, state: np.ndarray, t: float) -> np.ndarray:
        if self._gradient_func is None:
            raise NotImplementedError(
                "Gradient not available — construct with include_gradient=True."
            )
        return np.asarray(self._gradient_func(state, t), dtype=np.float64)
