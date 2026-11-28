"""
Vorticity computation from the velocity gradient tensor.

For a *d*-dimensional flow the vorticity has ``d(d−1)/2`` independent
components extracted from the antisymmetric part of the velocity gradient.
In 2-D this reduces to a single scalar; in 3-D it is the familiar curl
vector.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from lgr.core.dataframe import COL_L
from lgr.metrics.base import LagrangianMetric, register_metric

logger = logging.getLogger(__name__)


def _zonal_rate(df: pd.DataFrame, idx: int) -> np.ndarray | None:
    """Longitude rate ``dλ/dt`` (deg per unit time) at time row ``idx``.

    Finite-differenced from the stored positions over whichever adjacent
    interval exists, preferring the forward one so the estimate covers the
    same interval the velocity gradient was fitted on. Longitude differences
    are unwrapped into ``(-180, 180]`` so a dateline crossing reads as a small
    step rather than a ~360 deg jump.

    Returns ``None`` when no adjacent row is available, so the caller can drop
    the curvature term rather than silently using a wrong one.
    """

    if idx + 1 < len(df):
        lo, hi = idx, idx + 1
    elif idx - 1 >= 0:
        lo, hi = idx - 1, idx
    else:
        logger.warning(
            "spherical vorticity: no adjacent time row at index %d, so the "
            "2 sin(lat) * dlon/dt curvature term is omitted.", idx,
        )
        return None

    dt = float(df.iloc[hi]["time"] - df.iloc[lo]["time"])
    if not np.isfinite(dt) or dt == 0.0:
        logger.warning(
            "spherical vorticity: degenerate time step at index %d, so the "
            "curvature term is omitted.", idx,
        )
        return None

    lon0 = np.asarray(df.iloc[lo]["positions"])[:, 0]
    lon1 = np.asarray(df.iloc[hi]["positions"])[:, 0]
    dlon = (lon1 - lon0 + 180.0) % 360.0 - 180.0
    return dlon / dt


@register_metric
class VorticityMetric(LagrangianMetric):
    """Instantaneous vorticity diagnostic.

    Unlike the finite-time metrics (FTLE, LAVD, DRA) this is computed
    at each individual time step rather than over a time window.

    When ``spherical=True`` and *d* = 2 the metric assumes positions are
    (longitude°, latitude°) and velocities (λ̇, φ̇) in degrees per unit time,
    the convention produced by
    :meth:`lgr.data.gridded.GriddedVelocityField.velocity`.  The physical
    relative vorticity in that convention is

    .. math::

        \\zeta = \\frac{1}{R\\cos\\varphi}
                 \\left[\\partial_\\lambda v - \\partial_\\varphi(u\\cos\\varphi)\\right]
              = \\frac{L_{10}}{\\cos\\varphi}
              - \\cos\\varphi\\,L_{01}
              + 2\\sin\\varphi\\,\\dot\\lambda_{\\text{rad}}

    where :math:`\\dot\\lambda_{\\text{rad}} = (\\pi/180)\\,\\dot\\lambda`.  The
    Earth radius cancels, so ζ carries the inverse-time units of *L* (day⁻¹
    when *dt* is in days).

    The third term is the metric (curvature) contribution from
    :math:`\\partial_\\varphi(\\cos^2\\varphi)`.  It needs the zonal velocity,
    which is not stored on the DataFrame, so it is finite-differenced from the
    positions across the same interval the gradient was estimated on, with
    longitude differences unwrapped to ``(-180, 180]`` so a dateline crossing
    does not manufacture a spurious velocity.  If no adjacent time row is
    available the term is dropped and a warning is emitted, since silently
    returning the uncorrected value would be indistinguishable from the
    corrected one.
    """

    name: str = "vort"
    requires_2d: bool = False

    def compute(
        self,
        df: pd.DataFrame,
        idx0: int,
        idx1: int,
        *,
        n_particles: int,
        d: int,
        spherical: bool = False,
        **kwargs: Any,
    ) -> np.ndarray:
        """Return vorticity at time-step *idx0*.

        Fully vectorized — no per-particle loops.

        Parameters
        ----------
        spherical : bool, optional
            If ``True`` and *d* = 2, apply the cos(latitude) correction
            using particle latitudes from the ``positions`` column
            (column index 1).  Default ``False``.

        Returns
        -------
        np.ndarray
            Shape ``(n_elem, n_particles)`` squeezed, where
            ``n_elem = d*(d-1)//2``.
        """
        n_elem = d * (d - 1) // 2
        vort = np.full((n_elem, n_particles), np.nan)

        L_arr = df.iloc[idx0][COL_L]
        if L_arr is None:
            return vort.squeeze()

        # L_arr has shape (d, d, n_particles)
        if d == 2:
            if spherical:
                # Positions[:, 1] = latitude (degrees)
                lat_deg = df.iloc[idx0]["positions"][:, 1]
                lat_rad = np.deg2rad(lat_deg)
                cos_lat = np.cos(lat_rad)
                # Physical relative vorticity in curvilinear coords
                vort[0] = L_arr[1, 0, :] / cos_lat - cos_lat * L_arr[0, 1, :]
                lon_rate = _zonal_rate(df, idx0)
                if lon_rate is not None:
                    vort[0] += 2.0 * np.sin(lat_rad) * np.deg2rad(lon_rate)
            else:
                # ω_z = ∂v/∂x − ∂u/∂y  →  L[1,0,:] - L[0,1,:]
                vort[0] = L_arr[1, 0, :] - L_arr[0, 1, :]
        elif d == 3:
            # Standard curl: ω = ∇×v
            vort[0] = L_arr[2, 1, :] - L_arr[1, 2, :]  # ω_x
            vort[1] = L_arr[0, 2, :] - L_arr[2, 0, :]  # ω_y
            vort[2] = L_arr[1, 0, :] - L_arr[0, 1, :]  # ω_z
        else:
            # Generic antisymmetric extraction for d > 3
            c = 0
            for ii in range(d - 1, -1, -1):
                for jj in range(d - 1, -1, -1):
                    if jj < ii:
                        vort[c] = L_arr[ii, jj, :] - L_arr[jj, ii, :]
                        c += 1

        return vort.squeeze()
