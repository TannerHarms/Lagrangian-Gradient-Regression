"""
Arnold–Beltrami–Childress (ABC) flow — a canonical 3-D steady flow.

The ABC flow is an exact solution of the 3-D Euler equations that
exhibits Lagrangian chaos for generic parameter choices.  It is widely
used in the study of 3-D Lagrangian coherent structures [1]_, [2]_.

Velocity field
--------------
.. math::

    u &= A \\sin(z) + C \\cos(y) \\\\
    v &= B \\sin(x) + A \\cos(z) \\\\
    w &= C \\sin(y) + B \\cos(x)

The flow is :math:`2\\pi`-periodic in all three directions.

The velocity-gradient tensor is available analytically.

References
----------
.. [1] Dombre, T., Frisch, U., Greene, J. M., Hénon, M., Mehr, A., &
       Soward, A. M. (1986). *Chaotic streamlines in the ABC flows*.
       J. Fluid Mech., 167, 353–391.

.. [2] Haller, G. (2001). *Distinguished material surfaces and
       coherent structures in three-dimensional fluid flows*.
       Physica D, 149(4), 248–277.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from lgr.flows.base import FlowBase
from lgr.flows.registry import register_flow

# ---------------------------------------------------------------------------
# Default parameters — the "classical" choice that exhibits rich chaos
# ---------------------------------------------------------------------------

ABC_FLOW_DEFAULTS: Dict[str, float] = {
    "A": np.sqrt(3),
    "B": np.sqrt(2),
    "C": 1.0,
}

ABC_FLOW_DOMAIN: Dict[str, Any] = {
    "domain": [[0, 2 * np.pi], [0, 2 * np.pi], [0, 2 * np.pi]],
    "periodic": [True, True, True],
}


@register_flow
class ABCFlow(FlowBase):
    """Arnold–Beltrami–Childress (ABC) flow (3-D, steady).

    Parameters
    ----------
    parameters : dict, optional
        Keys ``"A"``, ``"B"``, ``"C"``.  Missing keys fall back to
        :data:`ABC_FLOW_DEFAULTS`.

    Examples
    --------
    >>> from lgr.flows import ABCFlow
    >>> flow = ABCFlow()
    >>> v = flow.velocity(np.array([1.0, 2.0, 3.0]), t=0.0)
    >>> v.shape
    (3,)
    """

    _name = "abc_flow"

    def __init__(
        self,
        parameters: dict[str, float] | None = None,
    ) -> None:
        params = {**ABC_FLOW_DEFAULTS, **(parameters or {})}
        super().__init__(parameters=params)
        self._A = float(params["A"])
        self._B = float(params["B"])
        self._C = float(params["C"])

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return 3

    @property
    def domain(self) -> dict[str, Any]:
        return ABC_FLOW_DOMAIN

    def velocity(self, state: np.ndarray, t: float) -> np.ndarray:
        """Evaluate the ABC velocity field (steady — *t* is ignored)."""
        x, y, z = state[0], state[1], state[2]
        A, B, C = self._A, self._B, self._C
        return np.array([
            A * np.sin(z) + C * np.cos(y),
            B * np.sin(x) + A * np.cos(z),
            C * np.sin(y) + B * np.cos(x),
        ])

    def gradient(self, state: np.ndarray, t: float) -> np.ndarray:
        """Analytical velocity gradient of the ABC flow.

        Returns
        -------
        np.ndarray
            Shape ``(3, 3)`` matrix :math:`\\nabla \\mathbf{v}` where
            entry ``(i, j)`` is :math:`\\partial v_i / \\partial x_j`.
            For a batch of points shaped ``(3, n)`` the result is ``(3, 3, n)``,
            matching :meth:`velocity` and the other flows.
        """
        x, y, z = state[0], state[1], state[2]
        A, B, C = self._A, self._B, self._C
        # The diagonal is identically zero, but it still has to carry the
        # batch shape: a bare 0.0 next to array-valued off-diagonals makes the
        # assembled array ragged, which is why this used to fail for any
        # vectorized input even though `velocity` accepted it.
        zero = np.zeros_like(np.asarray(x, dtype=float))
        return np.array([
            [zero,            -C * np.sin(y),  A * np.cos(z)],
            [B * np.cos(x),   zero,           -A * np.sin(z)],
            [-B * np.sin(x),  C * np.cos(y),  zero          ],
        ])
