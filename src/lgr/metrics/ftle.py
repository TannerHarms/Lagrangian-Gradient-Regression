"""
Finite-Time Lyapunov Exponent (FTLE) metric.

FTLE quantifies the maximum stretching rate of nearby trajectories over a
finite time horizon:

.. math::

    \\text{FTLE} = \\frac{1}{|T|} \\ln \\sqrt{\\lambda_{\\max}(C)}

where *C* is the right Cauchy–Green tensor.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.linalg as la
import pandas as pd

from lgr.core.dataframe import COL_C, COL_RELF
from lgr.metrics.base import LagrangianMetric, register_metric
from lgr.metrics.cauchy_green import CauchyGreenTensor


@register_metric
class FTLEMetric(LagrangianMetric):
    """Finite-Time Lyapunov Exponent diagnostic.

    Computes the right Cauchy–Green tensor *C* internally (or reuses it
    if already present) and extracts FTLE from its maximum eigenvalue.
    """

    name: str = "ftle"
    requires_2d: bool = False

    def compute(
        self,
        df: pd.DataFrame,
        idx0: int,
        idx1: int,
        *,
        n_particles: int,
        d: int,
        T: float = 1.0,
        **kwargs: Any,
    ) -> np.ndarray:
        """Return FTLE values, shape ``(n_particles, 1)``.

        Vectorized: computes eigenvalues for all valid particles at once
        via a single ``np.linalg.eigvalsh`` call on the batch.

        Parameters
        ----------
        T : float
            Time horizon of the integration window.
        """
        # Ensure C exists
        C_arr = CauchyGreenTensor.compute(df, idx0, idx1, n_particles, d)

        ftle = np.full((n_particles, 1), np.nan)

        relF_0 = df.iloc[idx0][COL_RELF]
        relF_end = df.iloc[idx1 - 1][COL_RELF]
        if relF_0 is None or relF_end is None:
            return ftle

        valid = ~np.isnan(relF_0[0, 0, :]) & ~np.isnan(relF_end[0, 0, :])
        # Also require no NaN in the C tensor itself
        valid &= ~np.any(np.isnan(C_arr), axis=(0, 1))

        valid_idx = np.where(valid)[0]
        if len(valid_idx) == 0:
            return ftle

        # Batch eigenvalue computation: transpose (d, d, n_valid) → (n_valid, d, d)
        C_batch = np.ascontiguousarray(C_arr[:, :, valid_idx].transpose(2, 0, 1))
        # eigvalsh is faster than eigvals for symmetric matrices and works batched
        lam_all = la.eigvalsh(C_batch)  # (n_valid, d)
        lam_max = lam_all[:, -1]        # eigvalsh returns sorted ascending

        # FTLE = (1/|T|) ln √(λ_max)  — valid for λ_max > 0
        pos_mask = lam_max > 0
        ftle_vals = np.full(len(valid_idx), np.nan)
        ftle_vals[pos_mask] = (
            (1.0 / np.abs(T)) * np.log(np.sqrt(lam_max[pos_mask]))
        )
        ftle[valid_idx, 0] = ftle_vals

        return ftle
