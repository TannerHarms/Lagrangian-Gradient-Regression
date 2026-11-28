"""
Double-gyre flow — a canonical 2-D test case for LCS methods.

The velocity field is defined analytically and optionally provides the
exact velocity-gradient tensor via symbolic differentiation (SymPy).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import sympy as sym

from lgr.flows.base import FlowBase
from lgr.flows.registry import register_flow

# Default parameters matching the standard double-gyre configuration
DOUBLE_GYRE_DEFAULTS: Dict[str, float] = {
    "A": 0.1,
    "epsilon": 0.1,
    "omega": 2 * np.pi / 10,
}

DOUBLE_GYRE_DOMAIN: Dict[str, Any] = {
    "domain": [[0, 2], [0, 1]],
    "periodic": [False, False],
}


@register_flow
class DoubleGyre(FlowBase):
    """Periodically perturbed double-gyre flow.

    Parameters
    ----------
    parameters : dict, optional
        Keys ``"A"``, ``"epsilon"``, ``"omega"``.  Missing keys fall back
        to :data:`DOUBLE_GYRE_DEFAULTS`.
    include_gradient : bool
        If ``True``, the analytical velocity gradient is pre-computed
        using SymPy at construction time.

    Examples
    --------
    >>> from lgr.flows import DoubleGyre
    >>> flow = DoubleGyre()
    >>> v = flow.velocity(np.array([0.5, 0.5]), t=0.0)
    >>> v.shape
    (2,)
    """

    _name = "double_gyre"

    def __init__(
        self,
        parameters: dict[str, float] | None = None,
        include_gradient: bool = True,
    ) -> None:
        params = {**DOUBLE_GYRE_DEFAULTS, **(parameters or {})}
        super().__init__(parameters=params)

        A = params["A"]
        epsilon = params["epsilon"]
        omega = params["omega"]

        # --- Build symbolic expressions --------------------------------
        xs = sym.symbols("x y")
        x, y, t = sym.symbols("x y t")

        a = epsilon * sym.sin(omega * t)
        b = 1 - 2 * epsilon * sym.sin(omega * t)
        f = a * xs[0] ** 2 + b * xs[0]

        u = -sym.pi * A * sym.sin(sym.pi * f) * sym.cos(sym.pi * xs[1])
        v_sym = sym.pi * A * sym.cos(sym.pi * f) * sym.sin(sym.pi * xs[1]) * (
            2 * a * xs[0] + b
        )
        U = [u, v_sym]

        self._velocity_func = sym.lambdify([xs, t], U, modules="numpy")

        # --- Analytical gradient (if requested) ------------------------
        if include_gradient:
            grad = [
                [sym.diff(u, x), sym.diff(u, y)],
                [sym.diff(v_sym, x), sym.diff(v_sym, y)],
            ]
            self._gradient_func = sym.lambdify([xs, t], grad, modules="numpy")
        else:
            self._gradient_func = None

    # ------------------------------------------------------------------
    # Interface implementation
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return 2

    @property
    def domain(self) -> dict[str, Any]:
        return DOUBLE_GYRE_DOMAIN

    def velocity(self, state: np.ndarray, t: float) -> np.ndarray:
        return np.asarray(self._velocity_func(state, t), dtype=np.float64)

    def gradient(self, state: np.ndarray, t: float) -> np.ndarray:
        if self._gradient_func is None:
            raise NotImplementedError(
                "Gradient not available — construct with include_gradient=True."
            )
        return np.asarray(self._gradient_func(state, t), dtype=np.float64)
