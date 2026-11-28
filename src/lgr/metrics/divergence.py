"""
Compressibility diagnostic via accumulated divergence.

For an incompressible flow the velocity divergence vanishes identically:

.. math::

    \\nabla \\cdot \\mathbf{v} = \\operatorname{tr}(L) = 0

The Lagrangian integral of divergence along a trajectory,

.. math::

    D(t_0, t_0 + T) = \\int_{t_0}^{t_0+T}
                       \\operatorname{tr}\\bigl(L(\\mathbf{x}(t), t)\\bigr)\\,dt ,

should be exactly zero for incompressible flow—any departure signals
compressibility (or estimation error).  A complementary check is the
determinant of the deformation gradient:

.. math::

    \\det F(t_0, t_0+T) = \\exp(D) ,

which equals 1 for volume-preserving (incompressible) flow.

Public API
----------
- :class:`DivergenceMetric` — registered ``LagrangianMetric`` that
  computes accumulated divergence and ``det(F)`` over a time window.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lgr.core.dataframe import COL_L, COL_RELF
from lgr.metrics.base import LagrangianMetric, register_metric

# Column names for divergence fields
COL_DIVERGENCE = "divergence"
COL_DET_F = "det_F"


@register_metric
class DivergenceMetric(LagrangianMetric):
    """Accumulated velocity divergence — a physics-informed compressibility test.

    At each time step the instantaneous divergence is ``tr(L)`` where
    ``L`` is the velocity-gradient tensor.  This metric integrates the
    divergence over the time window ``[idx0, idx1]`` with a left-endpoint
    Riemann sum, matching how the one-step Jacobians themselves are indexed
    (``relF[t]`` maps ``t`` to ``t+1``, so ``L[t]`` is the gradient *at* the
    left endpoint of the step it is multiplied by).

    It also computes ``det(F)`` of the composed deformation gradient over
    the same window, which should equal ``exp(D)`` and be unity for
    incompressible flows.

    The metric is registered under the name ``"divergence"`` and can be
    included in :func:`~lgr.core.pipeline.compute_metrics` via
    ``metric_list=["divergence"]``.
    """

    name = "divergence"
    requires_2d = False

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
        """Compute accumulated divergence over ``[idx0, idx1]``.

        Returns
        -------
        np.ndarray, shape ``(n_particles,)``
            Accumulated divergence :math:`D = \\int tr(L)\\,dt`.
        """
        accumulated = np.zeros(n_particles)

        for t in range(idx0, idx1):
            L_t = df.iloc[t].get(COL_L)
            if L_t is None:
                continue

            # tr(L) for each particle — L is (d, d, n_particles)
            div_t = np.trace(L_t, axis1=0, axis2=1)  # (n_particles,)

            # Time step
            if t + 1 < len(df):
                dt = df.iloc[t + 1]["time"] - df.iloc[t]["time"]
            else:
                dt = 0.0

            # Replace NaN with 0 so that intermittent particles don't
            # propagate NaN to all subsequent steps.
            accumulated += np.nan_to_num(div_t, nan=0.0) * dt

        return accumulated

    @staticmethod
    def compute_det_F(
        df: pd.DataFrame,
        idx0: int,
        idx1: int,
        n_particles: int,
        d: int,
    ) -> np.ndarray:
        """Compute ``det(F)`` of the composed deformation gradient.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with ``relF`` column.
        idx0, idx1 : int
            Start and end row indices.
        n_particles : int
            Number of particles.
        d : int
            Spatial dimension.

        Returns
        -------
        np.ndarray, shape ``(n_particles,)``
            ``det(F)`` for each particle.  Should be ≈1 for
            incompressible flow.
        """
        # Compose the one-step Jacobians
        A = np.broadcast_to(np.eye(d), (n_particles, d, d)).copy()

        for t in range(idx0, idx1):
            relF_t = df.iloc[t].get(COL_RELF)
            if relF_t is None:
                continue
            # relF_t is (d, d, n_particles) → transpose to (n_particles, d, d).
            # `np.transpose` returns a *view*, so this must be copied before the
            # NaN fill below: writing through the view would replace failed fits
            # with the identity inside the caller's ``relF`` column, silently
            # turning "no estimate" into "no deformation" for every metric
            # computed afterwards.
            F_t = np.transpose(relF_t, (2, 0, 1)).copy()
            # Replace NaN particles with identity
            nan_mask = np.isnan(F_t[:, 0, 0])
            F_t[nan_mask] = np.eye(d)
            A = np.einsum("nij,njk->nik", F_t, A)

        # det of each (d, d) block
        dets = np.linalg.det(A)
        return dets
