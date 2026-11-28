"""
Dynamic Rotation Angle (DRA).

.. math::

    \\text{DRA}(\\mathbf{x}_0) = \\int_{t_0}^{t_0 + T} \\omega(\\mathbf{x}(t)) \\, dt

DRA is defined only for 2-D flows and measures the cumulative rotation
of a fluid element.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from lgr.core.dataframe import COL_RELF, COL_VORTICITY
from lgr.metrics.base import LagrangianMetric, register_metric

logger = logging.getLogger(__name__)


@register_metric
class DRAMetric(LagrangianMetric):
    """Dynamic Rotation Angle diagnostic (2-D only)."""

    name: str = "dra"
    requires_2d: bool = True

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
        """Return DRA values, shape ``(n_particles, 1)``.

        Vectorized over particles.

        Raises
        ------
        ValueError
            If ``d != 2``.
        """
        if d != 2:
            logger.warning(
                "DRA is only defined for 2-D flows (got d=%d). Returning NaN.", d
            )
            return np.full((n_particles, 1), np.nan)

        relF_0 = df.iloc[idx0][COL_RELF]
        relF_end = df.iloc[idx1 - 1][COL_RELF]
        if relF_0 is None or relF_end is None:
            return np.full((n_particles, 1), np.nan)

        valid = ~np.isnan(relF_0[0, 0, :]) & ~np.isnan(relF_end[0, 0, :])
        valid_idx = np.where(valid)[0]
        if len(valid_idx) == 0:
            return np.full((n_particles, 1), np.nan)

        dra = np.zeros(n_particles)

        for i in range(idx0, idx1):
            vort = df.iloc[i][COL_VORTICITY]
            if vort is None:
                continue
            vort = np.atleast_1d(vort)
            dt = df.iloc[i + 1]["time"] - df.iloc[i]["time"]
            # Vectorized accumulation over all valid particles.
            # Replace NaN with 0 so that intermittently-missing particles
            # skip this time step instead of poisoning the accumulator.
            vort_valid = vort[valid_idx]
            np.nan_to_num(vort_valid, nan=0.0, copy=False)
            dra[valid_idx] += vort_valid * dt

        result = np.full((n_particles, 1), np.nan)
        result[valid_idx, 0] = dra[valid_idx]
        return result
