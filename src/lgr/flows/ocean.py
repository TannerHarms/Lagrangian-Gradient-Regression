"""Idealized Gulf-Stream-style meandering jet in geographic coordinates.

Outline Experiment G needs an ocean-style demonstration, and the honest
version of that needs a *reference*: without one, an ocean figure can only
say "the fields look plausible", which is not a result. Real gridded products
give neither an analytic velocity gradient nor a known deformation gradient,
so this module supplies a flow that is ocean-*shaped* -- geographic
coordinates, drifter-scale velocities, a meandering jet with detached eddies
-- and exactly differentiable, so the variational equation gives a true
reference to score against.

What it is not: real data. It is the controlled half of Experiment G. The
ingestion path for real drifters and real gridded currents is
:mod:`lgr.data`, and the workflow is identical -- the same estimators, the
same diagnostics -- but only the qualitative half of the story is available
there, and the paper has to say which is which.

Coordinates and units
---------------------
Positions are ``(longitude, latitude)`` in **degrees**, time is in **days**,
and velocities are ``(dlon/dt, dlat/dt)`` in **degrees per day** -- the same
convention :meth:`lgr.data.gridded.GriddedVelocityField.velocity` produces, so
a real field can be swapped in without touching anything downstream.

The streamfunction is mapped through the spherical metric,

.. math::

    \\dot\\lambda = -\\frac{1}{\\cos\\varphi}\\frac{\\partial\\psi}{\\partial\\varphi},
    \\qquad
    \\dot\\varphi = \\frac{1}{\\cos\\varphi}\\frac{\\partial\\psi}{\\partial\\lambda},

which is non-divergent under the spherical area element
:math:`\\cos\\varphi\\,d\\lambda\\,d\\varphi`. It is *not* divergent-free in flat
``(lon, lat)`` coordinates: the flat divergence is
:math:`\\tan\\varphi\\,\\dot\\varphi`. That is a real property of working in
geographic coordinates rather than a defect, and it means ``det F = 1`` is the
wrong reference-free check here -- the right one is
:math:`\\det F = \\exp\\!\\int \\tan\\varphi\\,\\dot\\varphi\\,dt`.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import sympy as sym

from lgr.flows.base import FlowBase
from lgr.flows.registry import register_flow

#: Loosely Gulf-Stream-like: a ~1.5 m/s core narrowing to a 1-degree width,
#: meanders of a few degrees amplitude propagating slowly eastward, and two
#: counter-rotating rings on either flank.
GULF_STREAM_DEFAULTS: Dict[str, Any] = {
    # Jet
    "u0": 1.15,          # deg/day at the core (~1.2 m/s at 36 N)
    "jet_lat": 36.5,     # deg N, mean axis latitude
    "jet_width": 1.05,   # deg, cross-stream half-width
    "meander_amp": 1.35,  # deg, meander amplitude
    "meander_wavelength": 8.0,   # deg of longitude
    "meander_speed": 0.32,       # deg/day, downstream phase speed
    # Two rings: (lon, lat, strength, radius)
    "eddies": (
        (-72.5, 38.6, 0.55, 1.15),    # cold-core ring north of the axis
        (-69.8, 34.4, -0.48, 1.05),   # warm-core ring to the south
    ),
    "eddy_drift": 0.10,  # deg/day, westward ring propagation
}

GULF_STREAM_DOMAIN: Dict[str, Any] = {
    "domain": [[-76.0, -66.0], [32.0, 41.0]],
    "periodic": [False, False],
    "units": {"position": "degrees", "time": "days", "velocity": "degrees/day"},
}


@register_flow
class GulfStreamJet(FlowBase):
    """Meandering western-boundary-current jet with detached rings.

    Parameters
    ----------
    parameters : dict, optional
        Overrides for :data:`GULF_STREAM_DEFAULTS`.
    include_gradient : bool
        Pre-compute the analytic velocity gradient with SymPy (default
        ``True``). This is what makes the exact variational reference
        available, so it should stay on for benchmarking.

    Examples
    --------
    >>> from lgr.flows import GulfStreamJet
    >>> flow = GulfStreamJet()
    >>> v = flow.velocity(np.array([-72.0, 36.5]), t=0.0)
    >>> v.shape
    (2,)
    """

    _name = "gulf_stream_jet"

    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        include_gradient: bool = True,
    ) -> None:
        params = {**GULF_STREAM_DEFAULTS, **(parameters or {})}
        super().__init__(parameters=params)

        lon, lat, t = sym.symbols("lon lat t")
        coords = (lon, lat)

        u0 = float(params["u0"])
        lat0 = float(params["jet_lat"])
        width = float(params["jet_width"])
        amp = float(params["meander_amp"])
        wavelength = float(params["meander_wavelength"])
        speed = float(params["meander_speed"])
        drift = float(params["eddy_drift"])

        wavenumber = 2.0 * sym.pi / wavelength

        # Meandering jet axis, and a Bickley-like cross-stream profile about it.
        axis = lat0 + amp * sym.sin(wavenumber * (lon - speed * t))
        psi = -u0 * width * sym.tanh((lat - axis) / width)

        # Rings, drifting westward, as localized streamfunction anomalies.
        for eddy_lon, eddy_lat, strength, radius in params["eddies"]:
            dx = lon - (eddy_lon - drift * t)
            dy = lat - eddy_lat
            psi += strength * radius * sym.exp(-(dx**2 + dy**2) / (2.0 * radius**2))

        # Spherical metric: non-divergent under cos(lat) dlon dlat.
        cos_lat = sym.cos(lat * sym.pi / 180.0)
        u_expr = -sym.diff(psi, lat) / cos_lat
        v_expr = sym.diff(psi, lon) / cos_lat

        self._velocity_func = sym.lambdify([coords, t], [u_expr, v_expr], modules="numpy")
        if include_gradient:
            gradient = [
                [sym.diff(u_expr, lon), sym.diff(u_expr, lat)],
                [sym.diff(v_expr, lon), sym.diff(v_expr, lat)],
            ]
            self._gradient_func = sym.lambdify([coords, t], gradient, modules="numpy")
        else:
            self._gradient_func = None

        self._streamfunction = sym.lambdify([coords, t], psi, modules="numpy")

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
        return GULF_STREAM_DOMAIN

    def velocity(self, state: np.ndarray, t: float) -> np.ndarray:
        return np.asarray(self._velocity_func(state, t), dtype=np.float64)

    def gradient(self, state: np.ndarray, t: float) -> np.ndarray:
        if self._gradient_func is None:
            raise NotImplementedError(
                "Gradient not available — construct with include_gradient=True."
            )
        raw = self._gradient_func(state, t)
        arr = np.asarray(state, dtype=np.float64)
        if arr.ndim == 1:
            return np.asarray(raw, dtype=np.float64)
        # Constant entries can come back as scalars from lambdify; broadcast
        # each one so a batch of points returns (2, 2, n) like the other flows.
        n = arr.shape[1]
        out = np.empty((2, 2, n), dtype=np.float64)
        for i in range(2):
            for j in range(2):
                out[i, j] = np.broadcast_to(np.asarray(raw[i][j], dtype=np.float64), (n,))
        return out

    def streamfunction(self, state: np.ndarray, t: float) -> np.ndarray:
        """Streamfunction value, for contouring the jet and the rings."""

        return np.asarray(self._streamfunction(state, t), dtype=np.float64)


__all__ = ["GULF_STREAM_DEFAULTS", "GULF_STREAM_DOMAIN", "GulfStreamJet"]
