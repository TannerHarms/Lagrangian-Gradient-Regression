"""
Lagrangian-Averaged Vorticity Deviation (LAVD).

.. math::

    \\text{LAVD}(\\mathbf{x}_0) = \\int_{t_0}^{t_0 + T}
        |\\omega(\\mathbf{x}(t)) - \\bar{\\omega}(t)| \\, dt

LAVD identifies rotationally coherent vortices (elliptic LCS).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lgr.core.dataframe import COL_RELF, COL_VORTICITY
from lgr.metrics.base import LagrangianMetric, register_metric


@register_metric
class LAVDMetric(LagrangianMetric):
    """Lagrangian-Averaged Vorticity Deviation diagnostic."""

    name: str = "lavd"
    requires_2d: bool = False

    def compute(
        self,
        df: pd.DataFrame,
        idx0: int,
        idx1: int,
        *,
        n_particles: int,
        d: int,
        **kwargs: Any,
    ) -> np.ndarray:
        """Return LAVD values, shape ``(n_particles, 1)``.

        Vectorized over particles.  In 2-D the vorticity is scalar and
        LAVD uses the absolute deviation.  In 3-D (and higher) the
        vorticity is a vector and the Euclidean norm of the deviation
        is used:

        .. math::

            \\text{LAVD} = \\int \\|\\boldsymbol{\\omega}(t)
                           - \\bar{\\boldsymbol{\\omega}}(t)\\| \\, dt
        """
        lavd = np.zeros(n_particles)

        relF_0 = df.iloc[idx0][COL_RELF]
        relF_end = df.iloc[idx1 - 1][COL_RELF]
        if relF_0 is None or relF_end is None:
            return np.full((n_particles, 1), np.nan)

        valid = ~np.isnan(relF_0[0, 0, :]) & ~np.isnan(relF_end[0, 0, :])
        valid_idx = np.where(valid)[0]
        if len(valid_idx) == 0:
            return np.full((n_particles, 1), np.nan)

        for i in range(idx0, idx1):
            vort = df.iloc[i][COL_VORTICITY]
            if vort is None:
                continue
            vort = np.atleast_2d(vort)  # (n_comp, n_particles)
            vort_valid = vort[:, valid_idx]
            finite_cols = np.any(np.isfinite(vort_valid), axis=0)
            if not np.any(finite_cols):
                continue

            # Spatial mean at this time step (over valid particles)
            avg_vort = np.nanmean(
                vort_valid[:, finite_cols], axis=1, keepdims=True
            )  # (n_comp, 1)

            dt = df.iloc[i + 1]["time"] - df.iloc[i]["time"]

            # Deviation for all valid particles at once: (n_comp, n_valid)
            dev = vort_valid - avg_vort
            # Norm along component axis → (n_valid,)
            norms = np.linalg.norm(dev, axis=0)
            # Replace NaN with 0 so that intermittently-missing particles
            # skip this time step instead of poisoning the accumulator.
            np.nan_to_num(norms, nan=0.0, copy=False)
            lavd[valid_idx] += norms * dt

        result = np.full((n_particles, 1), np.nan)
        result[valid_idx, 0] = lavd[valid_idx]
        return result
