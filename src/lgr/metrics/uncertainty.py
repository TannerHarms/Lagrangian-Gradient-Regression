"""
Uncertainty propagation from regression residuals to LCS diagnostics.

The core idea: after estimating :math:`F` from :math:`X_1 \\approx F\\,X_0`,
the residual matrix :math:`R = X_1 - F\\,X_0` yields a noise-variance
estimate

.. math::

    \\hat\\sigma^2 = \\frac{\\|R\\|_F^2}{d\\,(M - d)}

The covariance of ``vec(F)`` under the standard linear-model assumption is

.. math::

    \\operatorname{Cov}\\!\\bigl(\\operatorname{vec}(F)\\bigr)
    = \\hat\\sigma^2 \\; I_d \\otimes (X_0\\,X_0^\\top)^{-1}

Throughout this module ``vec`` stacks the **rows** of *F*
(``F.ravel(order="C")``), i.e. index ``i*d + j`` holds ``F[i, j]``.  That is
the ordering for which the Kronecker form above is correct: the rows of *F*
are the independent regressions, so the covariance is block-diagonal in the
row index.  Any gradient contracted against these matrices must use the same
row-major ravel.

This is propagated through the Cauchy–Green tensor
:math:`C = F^\\top F` and the FTLE formula
:math:`\\text{FTLE} = \\frac{1}{2T}\\ln\\lambda_{\\max}(C)` via
first-order (delta-method) perturbation theory.

Public API
----------
- :func:`residual_covariance` — ``Cov(vec(F))`` from ``X0, X1, F``.
- :func:`ftle_uncertainty` — scalar ``σ_FTLE`` for each particle.
- :class:`UncertaintyMetric` — registered ``LagrangianMetric`` that
  computes per-particle FTLE uncertainty and stores it in the DataFrame.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lgr.core.dataframe import COL_C, COL_FTLE, COL_RELF
from lgr.metrics.base import LagrangianMetric, register_metric

# Column names for uncertainty fields
COL_RESIDUAL_VAR = "residual_var"
COL_F_COV_TRACE = "F_cov_trace"
COL_FTLE_UNCERTAINTY = "ftle_uncertainty"


# ------------------------------------------------------------------
# Pure-function helpers
# ------------------------------------------------------------------


def residual_covariance(
    X0: np.ndarray,
    X1: np.ndarray,
    F: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute noise variance and ``Cov(vec(F))`` from regression residuals.

    Parameters
    ----------
    X0 : (d, M)
        Reference displacements.
    X1 : (d, M)
        Target displacements.
    F : (d, d)
        Estimated deformation gradient.

    Returns
    -------
    sigma2 : float
        Estimated noise variance :math:`\\hat\\sigma^2`.
    cov_vecF : (d*d, d*d)
        Covariance matrix for ``vec(F)``.
    """
    d, M = X0.shape
    R = X1 - F @ X0  # (d, M)
    dof = max(1, d * M - d * d)
    sigma2 = float(np.sum(R ** 2) / dof)

    # (X0 X0^T)^{-1}  — shape (d, d)
    G = X0 @ X0.T
    try:
        G_inv = np.linalg.inv(G)
    except np.linalg.LinAlgError:
        G_inv = np.linalg.pinv(G)

    cov_vecF = sigma2 * np.kron(np.eye(d), G_inv)
    return sigma2, cov_vecF


def ftle_uncertainty(
    F: np.ndarray,
    cov_vecF: np.ndarray,
    T: float,
) -> float:
    """First-order FTLE uncertainty from ``Cov(vec(F))``.

    Uses the delta method:

    .. math::

        \\operatorname{Var}(\\text{FTLE})
        \\approx \\nabla_{\\text{vec}(F)}\\!\\text{FTLE}^\\top
                 \\;\\Sigma_{\\text{vec}(F)}\\;
                 \\nabla_{\\text{vec}(F)}\\!\\text{FTLE}

    Parameters
    ----------
    F : (d, d)
        Deformation gradient.
    cov_vecF : (d*d, d*d)
        Covariance of ``vec(F)`` with ``vec`` stacking the **rows** of *F*
        (see the module docstring).
    T : float
        Time horizon.

    Returns
    -------
    float
        Standard deviation of FTLE (σ_FTLE).
    """
    d = F.shape[0]
    C = F.T @ F
    eigvals, eigvecs = np.linalg.eigh(C)
    lam_max = eigvals[-1]
    v = eigvecs[:, -1]  # (d,)

    if lam_max <= 0:
        return 0.0

    # ∂λ/∂F_ij = 2 * (F v)_i * v_j  → 2 * outer(Fv, v)
    Fv = F @ v  # (d,)
    dlam_dF = 2.0 * np.outer(Fv, v)  # (d, d)

    # `vec` here is ROW-major (rows of F stacked), matching the Kronecker
    # ordering produced by `residual_covariance` and `GPRegression`:
    # Cov(vec(F)) = sigma^2 * kron(I_d, G_inv) is block-diagonal in the row
    # index, because the rows of F are the independent regressions. Ravelling
    # column-major here would silently pair the gradient with a transposed
    # covariance and bias sigma_FTLE whenever G_inv is anisotropic.
    dlam_dvecF = dlam_dF.ravel(order="C")

    # ∂FTLE/∂λ = 1 / (2T λ)
    dftle_dlam = 1.0 / (2.0 * T * lam_max)

    grad_ftle = dftle_dlam * dlam_dvecF  # (d²,)

    var_ftle = float(grad_ftle @ cov_vecF @ grad_ftle)
    return float(np.sqrt(max(0.0, var_ftle)))


# ------------------------------------------------------------------
# Vectorised batch computation (for pipeline use)
# ------------------------------------------------------------------


def compute_ftle_uncertainty_batch(
    relF_array: np.ndarray,
    residual_var_array: np.ndarray,
    X0X0T_inv_trace_array: np.ndarray,
    T: float,
    n_particles: int,
    d: int,
) -> np.ndarray:
    """Batch FTLE uncertainty for all particles at a single time step.

    Parameters
    ----------
    relF_array : (d, d, n_particles)
        Composed deformation gradients over [idx0, idx1].
    residual_var_array : (n_particles,)
        Per-particle mean residual variance (averaged over time steps).
    X0X0T_inv_trace_array : (n_particles,)
        Per-particle mean trace of (X0 X0^T)^{-1}.
    T : float
        Time horizon.
    n_particles : int
        Number of particles.
    d : int
        Spatial dimension.

    Returns
    -------
    (n_particles,) ndarray
        σ_FTLE for each particle.
    """
    result = np.full(n_particles, np.nan)

    for p in range(n_particles):
        F_p = relF_array[:, :, p]
        if np.any(np.isnan(F_p)):
            continue
        sigma2 = residual_var_array[p]
        tr_inv = X0X0T_inv_trace_array[p]
        if np.isnan(sigma2) or np.isnan(tr_inv):
            continue

        # Approximate Cov(vec(F)): for composed F this is a lower bound,
        # but provides a useful first-order approximation.
        cov_vecF = sigma2 * tr_inv * np.eye(d * d) / d
        result[p] = ftle_uncertainty(F_p, cov_vecF, T)

    return result


# ------------------------------------------------------------------
# LagrangianMetric subclass for pipeline integration
# ------------------------------------------------------------------


@register_metric
class UncertaintyMetric(LagrangianMetric):
    """FTLE uncertainty via regression-residual propagation.

    Requires that :func:`~lgr.core.pipeline.compute_jacobians` was called
    with ``store_residuals=True`` so that per-particle residual statistics
    are available in the DataFrame columns ``residual_var`` and
    ``F_cov_trace``.
    """

    name = "uncertainty"
    requires_2d = False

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
        """Compute per-particle σ_FTLE over ``[idx0, idx1]``."""
        # Composed Cauchy-Green C should already be stored
        C = df.iloc[idx0].get(COL_C)
        if C is None:
            return np.full(n_particles, np.nan)

        # Gather per-step residual statistics in the window
        res_vars = []
        cov_traces = []
        for t in range(idx0, idx1):
            rv = df.iloc[t].get(COL_RESIDUAL_VAR)
            ct = df.iloc[t].get(COL_F_COV_TRACE)
            if rv is not None and ct is not None:
                res_vars.append(rv)
                cov_traces.append(ct)

        if len(res_vars) == 0:
            return np.full(n_particles, np.nan)

        # Average residual statistics over the time window
        avg_res_var = np.nanmean(np.stack(res_vars), axis=0)    # (n_particles,)
        avg_cov_tr = np.nanmean(np.stack(cov_traces), axis=0)   # (n_particles,)

        # Get the composed relF over the full window (from Cauchy-Green)
        relF_composed = df.iloc[idx0].get(COL_RELF)
        if relF_composed is None:
            return np.full(n_particles, np.nan)

        return compute_ftle_uncertainty_batch(
            relF_composed, avg_res_var, avg_cov_tr,
            T, n_particles, d,
        )
