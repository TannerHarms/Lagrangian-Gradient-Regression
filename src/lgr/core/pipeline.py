"""
Pipeline orchestration — high-level functions that drive the LGR workflow.

The canonical pipeline is::

    df = generate_dataframe(particles, K)
    compute_jacobians(df, kernel=PseudoinverseRegression())
    compute_metrics(df, T_max)
    generate_fields(df, grid_vectors)
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

from lgr.core.dataframe import (
    COL_C,
    COL_DRA,
    COL_FTLE,
    COL_KNN,
    COL_L,
    COL_LAVD,
    COL_POSITIONS,
    COL_RELF,
    COL_SCALAR_FIELDS,
    COL_VORTICITY,
)
from lgr.metrics.uncertainty import COL_F_COV_TRACE, COL_RESIDUAL_VAR
from lgr.interpolation.base import Interpolator
from lgr.interpolation.griddata_interp import GridDataInterpolator
from lgr.metrics.base import LagrangianMetric
from lgr.metrics.cauchy_green import CauchyGreenTensor
from lgr.metrics.dra import DRAMetric
from lgr.metrics.ftle import FTLEMetric
from lgr.metrics.lavd import LAVDMetric
from lgr.metrics.vorticity import VorticityMetric
from lgr.regression.base import RegressionKernel
from lgr.regression.pseudoinverse import PseudoinverseRegression

logger = logging.getLogger(__name__)

# ======================================================================
# Jacobian computation
# ======================================================================


def _estimate_jacobian_for_particle(
    i: int,
    valid: np.ndarray,
    positions0: np.ndarray,
    positions1: np.ndarray,
    knn_all: np.ndarray,
    d: int,
    kernel: RegressionKernel,
    store_residuals: bool = False,
    max_cond: float | None = None,
) -> tuple[np.ndarray, float, float] | np.ndarray | None:
    """Estimate the deformation gradient for a single particle.

    Returns *F* (or ``(F, σ², tr_inv)`` when *store_residuals* is True),
    or ``None`` if the particle is invalid / has no neighbours.
    This is a module-level function so it can be used with joblib.
    """
    if not valid[i]:
        return None

    knn_row = knn_all[i]
    if np.all(np.isnan(knn_row)):
        return None

    O0 = positions0[i]
    O1 = positions1[i]

    # Build neighbour displacement matrices — skip index 0 (self)
    neighbour_idx = knn_row[1:]
    # Mask out NaN and invalid neighbours
    good = ~np.isnan(neighbour_idx)
    neighbour_idx_clean = neighbour_idx[good].astype(int)
    good_and_valid = valid[neighbour_idx_clean].astype(bool)
    neighbour_idx_clean = neighbour_idx_clean[good_and_valid]

    if len(neighbour_idx_clean) == 0:
        return None

    # Need at least d neighbours for a well-posed d×d regression
    if len(neighbour_idx_clean) < d:
        return None

    # Vectorized displacement computation
    X0 = (positions0[neighbour_idx_clean] - O0).T  # (d, M)
    X1 = (positions1[neighbour_idx_clean] - O1).T  # (d, M)

    # Check conditioning of the input displacement matrix.
    # If the neighbours are nearly collinear, the regression is
    # ill-posed and the resulting F is unreliable.
    # Use a fast det/norm ratio instead of SVD-based np.linalg.cond.
    G = X0 @ X0.T  # (d, d) — reused later if store_residuals
    det_G = np.linalg.det(G)
    # `det(G)` has units of length^(2d), so an absolute floor is a different
    # test at every data scale: it silently rejects legitimate neighbourhoods
    # for ocean drifters in degrees, or any small-displacement dataset, while
    # passing anything measured in large units. Compare against the isotropic
    # determinant the neighbourhood's own scale would produce instead, which
    # makes the test dimensionless and purely about shape.
    scale_G = float(np.trace(G)) / d
    if not np.isfinite(det_G) or det_G <= 1e-12 * scale_G**d:  # near-singular
        return None
    # Cheap condition proxy: ||G||_F^d / |det(G)|  ≥  cond(G)^{d-1}.
    # For d=2 this is exact: cond_proxy = (a²+b²+c²+d²)/|det|.
    norm_G = np.sum(G * G)     # squared Frobenius norm (no sqrt needed)
    if norm_G / (abs(det_G) ** (2.0 / d)) > 1e12:
        return None

    new_F = kernel(X0, X1)
    if np.any(np.isnan(new_F)):
        return None

    # Reject F estimates with pathologically large condition number.
    if max_cond is not None:
        # This used to use sqrt(||F||_F^2 / |det F|) as a "fast proxy", but
        # that quantity is sqrt(cond) -- so the documented threshold of 250
        # was really enforcing cond > 62500. `F` is d x d with d <= 3, so its
        # SVD is negligible beside the (d, M) matmuls in the kernel solve
        # above; take the exact condition number and let the threshold mean
        # what the docstring says.
        if not np.all(np.isfinite(new_F)):
            return None
        cond_F = float(np.linalg.cond(new_F))
        if not np.isfinite(cond_F) or cond_F > max_cond:
            return None

    if store_residuals:
        M = X0.shape[1]
        R = X1 - new_F @ X0
        dof = max(1, d * M - d * d)
        sigma2 = float(np.sum(R ** 2) / dof)
        # G = X0 @ X0.T already computed above
        try:
            G_inv = np.linalg.inv(G)
        except np.linalg.LinAlgError:
            G_inv = np.linalg.pinv(G)
        tr_inv = float(np.trace(G_inv))
        return new_F, sigma2, tr_inv

    return new_F


def compute_jacobians(
    df: pd.DataFrame,
    kernel: RegressionKernel | None = None,
    n_jobs: int = 1,
    store_residuals: bool = False,
    max_cond: float | None = None,
) -> None:
    """Estimate flow-map Jacobians and velocity gradients in-place.

    For each particle at each time step, the one-step deformation gradient
    *F* is estimated from the KNN neighbourhood using the supplied
    ``kernel``.  The velocity gradient is computed as *L = (F − I) / dt*.

    Parameters
    ----------
    df : pd.DataFrame
        Time-oriented DataFrame produced by :func:`generate_dataframe`.
    kernel : RegressionKernel, optional
        Regression strategy.  Defaults to :class:`PseudoinverseRegression`.
    n_jobs : int, optional
        Number of parallel workers for Jacobian estimation.  ``1`` (default)
        runs sequentially.  ``-1`` uses all available CPU cores.  Values
        > 1 use ``joblib.Parallel`` with the threading backend (the work is
        NumPy-bound and releases the GIL, so threads avoid the per-task
        pickling that a process pool would pay).
    store_residuals : bool, optional
        If ``True``, compute and store per-particle regression residual
        statistics (``residual_var``, ``F_cov_trace``) needed for
        uncertainty propagation.  Default ``False``.
    max_cond : float or None, optional
        Maximum allowed 2-norm condition number for a one-step deformation
        gradient *F*.  Estimates with ``cond(F) > max_cond`` are
        discarded (set to NaN).  Useful for filtering out pathological
        regressions caused by boundary effects, sparse/collinear
        neighbours, or flow discontinuities.  ``None`` (default) disables
        the check.  A good starting value is **250** for clean analytic
        flows and **100** for noisy / real-world data.

        .. versionchanged:: 0.2
           The check previously compared ``sqrt(cond)`` against this
           threshold, so it was ~250x more permissive than documented.  It
           now compares the condition number itself; runs that relied on the
           old behaviour should raise ``max_cond`` accordingly.
    """
    if kernel is None:
        kernel = PseudoinverseRegression()

    n_steps = len(df)
    n_particles = (
        len(df.iloc[0][COL_KNN])
        if len(df.iloc[0][COL_KNN]) > 0
        else len(df.iloc[0]["inframe"])
    )
    d = df.iloc[0][COL_POSITIONS].shape[1]
    eye_d = np.eye(d)

    df[COL_RELF] = None
    df[COL_L] = None
    if store_residuals:
        df[COL_RESIDUAL_VAR] = None
        df[COL_F_COV_TRACE] = None

    use_parallel = n_jobs != 1

    if use_parallel:
        from joblib import Parallel, delayed

    for t in range(n_steps - 1):
        if t % 25 == 0:
            logger.info("Regression: t = %.4f", df.iloc[t]["time"])

        df0 = df.iloc[t]
        df1 = df.iloc[t + 1]
        dt = df1["time"] - df0["time"]

        valid = df0["valid"]
        positions0 = df0[COL_POSITIONS]
        positions1 = df1[COL_POSITIONS]
        knn_all = df0[COL_KNN]
        n_p = len(valid)

        jacobian = np.full((d, d, n_p), np.nan)
        L = np.full((d, d, n_p), np.nan)
        res_var = np.full(n_p, np.nan) if store_residuals else None
        cov_tr = np.full(n_p, np.nan) if store_residuals else None

        if use_parallel:
            results = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_estimate_jacobian_for_particle)(
                    i, valid, positions0, positions1, knn_all, d, kernel,
                    store_residuals, max_cond,
                )
                for i in range(n_p)
            )
            for i, res in enumerate(results):
                if res is not None:
                    if store_residuals:
                        F_i, s2_i, tr_i = res
                        jacobian[:, :, i] = F_i
                        L[:, :, i] = (F_i - eye_d) / dt
                        res_var[i] = s2_i
                        cov_tr[i] = tr_i
                    else:
                        jacobian[:, :, i] = res
                        L[:, :, i] = (res - eye_d) / dt
        else:
            for i in range(n_p):
                res = _estimate_jacobian_for_particle(
                    i, valid, positions0, positions1, knn_all, d, kernel,
                    store_residuals, max_cond,
                )
                if res is not None:
                    if store_residuals:
                        F_i, s2_i, tr_i = res
                        jacobian[:, :, i] = F_i
                        L[:, :, i] = (F_i - eye_d) / dt
                        res_var[i] = s2_i
                        cov_tr[i] = tr_i
                    else:
                        jacobian[:, :, i] = res
                        L[:, :, i] = (res - eye_d) / dt

        df.at[df.index[t], COL_RELF] = jacobian
        df.at[df.index[t], COL_L] = L
        if store_residuals:
            df.at[df.index[t], COL_RESIDUAL_VAR] = res_var
            df.at[df.index[t], COL_F_COV_TRACE] = cov_tr

    # Diagnostic: report how many Jacobians were successfully estimated
    n_valid_total = 0
    n_nan_total = 0
    for t in range(n_steps - 1):
        F_t = df.iloc[t][COL_RELF]
        if F_t is not None:
            n_ok = int(np.sum(~np.isnan(F_t[0, 0, :])))
            n_valid_total += n_ok
            n_nan_total += F_t.shape[2] - n_ok
    if n_nan_total > 0:
        frac = n_nan_total / max(1, n_valid_total + n_nan_total)
        logger.warning(
            "Jacobian estimation: %.1f%% of particle-steps were NaN "
            "(%d NaN / %d total). Consider increasing kNN, raising "
            "regularization, or lowering max_cond threshold.",
            100 * frac, n_nan_total, n_valid_total + n_nan_total,
        )


# ======================================================================
# Metric computation
# ======================================================================

# Default metric names — kept in sync with the metric classes
_DEFAULT_METRICS = ("ftle", "lavd", "dra", "vort")


def compute_metrics(
    df: pd.DataFrame,
    T_max: float,
    metric_list: Sequence[str] | str = "all",
    spherical: bool = False,
) -> None:
    """Compute Lagrangian coherent structure diagnostics in-place.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame that already has ``relF`` and ``L`` columns (i.e.
        :func:`compute_jacobians` has been called).
    T_max : float
        Time horizon for finite-time metrics (FTLE, LAVD, DRA).
    metric_list : sequence of str or ``"all""
        Which metrics to compute.  Recognised names: ``"ftle"``,
        ``"lavd"``, ``"dra"``, ``"vort"``.
    spherical : bool, optional
        If ``True`` and *d* = 2, apply the cos(latitude) correction
        to vorticity using particle latitudes (column index 1 of
        ``positions``).  This converts the coordinate-space vorticity
        to physical relative vorticity.  Default ``False``.
    """
    if metric_list == "all":
        metric_list = list(_DEFAULT_METRICS)

    d = df.iloc[0][COL_POSITIONS].shape[1]
    n_particles = df.iloc[0][COL_POSITIONS].shape[0]
    n_steps = len(df)

    # Allocate columns -----------------------------------------------
    df[COL_VORTICITY] = None
    if "ftle" in metric_list:
        df[COL_C] = None
        df[COL_FTLE] = None
    if "lavd" in metric_list:
        df[COL_LAVD] = None
    if "dra" in metric_list:
        df[COL_DRA] = None

    # -- Vorticity at every time step ---------------------------------
    for idx in range(n_steps - 1):
        _calc_vorticity(df, idx, d, n_particles, spherical=spherical)

    # -- Finite-time metrics ------------------------------------------
    for i in range(n_steps - 1):
        if i % 25 == 0:
            logger.info("Metrics: t = %.4f", df.iloc[i]["time"])

        # Determine the second index j such that the window [i, i+j] ≈ T_max
        T = 0.0
        j = 0
        enough_data = True
        while T < T_max - 1e-6:
            if i + j + 1 > n_steps - 1:
                enough_data = False
                break
            dt = df.iloc[i + j + 1]["time"] - df.iloc[i + j]["time"]
            j += 1
            T += dt

        if not enough_data:
            continue

        if "ftle" in metric_list:
            _calc_cauchy_green(df, i, i + j, d, n_particles)
            _calc_ftle(df, i, i + j, T, n_particles)
        if "lavd" in metric_list:
            _calc_lavd(df, i, i + j, n_particles)
        if "dra" in metric_list:
            _calc_dra(df, i, i + j, d, n_particles)


# ======================================================================
# Scalar field generation (interpolation onto a grid)
# ======================================================================


def generate_fields(
    df: pd.DataFrame,
    grid_vectors: Sequence[np.ndarray],
    metric_list: Sequence[str] | str = "all",
    interpolator: Interpolator | None = None,
    mask: np.ndarray | None = None,
) -> None:
    """Interpolate scattered metric data onto a uniform grid.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with computed metrics (after :func:`compute_metrics`).
    grid_vectors : sequence of np.ndarray
        One 1-D array per spatial dimension (e.g. ``[xvec, yvec]``).
    metric_list : sequence of str or ``"all"``
        Which metrics to interpolate.
    interpolator : Interpolator, optional
        Interpolation strategy.  Defaults to
        :class:`~lgr.interpolation.griddata_interp.GridDataInterpolator`.
    mask : np.ndarray or None
        Boolean mask applied to the output grids.
    """
    if metric_list == "all":
        metric_list = list(_DEFAULT_METRICS)
    if interpolator is None:
        interpolator = GridDataInterpolator()

    n_steps = len(df)
    df[COL_SCALAR_FIELDS] = None

    _metric_col_map = {
        "ftle": COL_FTLE,
        "lavd": COL_LAVD,
        "dra": COL_DRA,
        "vort": COL_VORTICITY,
    }

    for t in range(n_steps - 1):
        if t % 25 == 0:
            logger.info("Interpolation: t = %.4f", df.iloc[t]["time"])

        dft = df.iloc[t]
        pos = dft[COL_POSITIONS]
        scalar_fields: dict[str, np.ndarray | None] = {}

        for s in metric_list:
            col_name = _metric_col_map.get(s)
            if col_name is None:
                continue
            data = dft.get(col_name)
            if data is None:
                scalar_fields[s] = None
                continue

            try:
                data_flat = np.asarray(data).ravel()
                valid_mask = ~np.isnan(data_flat)
                if not np.any(valid_mask) or np.all(data_flat[valid_mask] == 0.0):
                    scalar_fields[s] = None
                    continue

                positions_valid = pos[valid_mask]
                values_valid = data_flat[valid_mask]

                field = interpolator(positions_valid, values_valid,
                                     grid_vectors, mask=mask)
                scalar_fields[s] = field
            except Exception:
                logger.debug("Interpolation failed for metric '%s' at t=%d", s, t)
                continue

        df.at[df.index[t], COL_SCALAR_FIELDS] = scalar_fields


# ======================================================================
# Private metric helpers — thin wrappers around the metric classes
# ======================================================================

_vorticity_metric = VorticityMetric()
_ftle_metric = FTLEMetric()
_lavd_metric = LAVDMetric()
_dra_metric = DRAMetric()


def _calc_vorticity(
    df: pd.DataFrame, idx: int, d: int, n_particles: int,
    *, spherical: bool = False,
) -> None:
    """Compute vorticity from the velocity gradient at a single time step."""
    result = _vorticity_metric.compute(
        df, idx, idx, n_particles=n_particles, d=d, spherical=spherical
    )
    df.at[df.index[idx], COL_VORTICITY] = result


def _calc_cauchy_green(
    df: pd.DataFrame, idx0: int, idx1: int, d: int, n_particles: int
) -> None:
    """Compose one-step Jacobians and compute the Cauchy-Green tensor."""
    C = CauchyGreenTensor.compute(df, idx0, idx1, n_particles, d)
    df.at[df.index[idx0], COL_C] = C


def _calc_ftle(
    df: pd.DataFrame, idx0: int, idx1: int, T: float, n_particles: int
) -> None:
    """Compute FTLE from the Cauchy-Green tensor eigenvalues."""
    d = df.iloc[idx0][COL_POSITIONS].shape[1]
    result = _ftle_metric.compute(
        df, idx0, idx1, n_particles=n_particles, d=d, T=T
    )
    df.at[df.index[idx0], COL_FTLE] = result


def _calc_lavd(
    df: pd.DataFrame, idx0: int, idx1: int, n_particles: int
) -> None:
    """Compute LAVD (Lagrangian-Averaged Vorticity Deviation)."""
    d = df.iloc[idx0][COL_POSITIONS].shape[1]
    result = _lavd_metric.compute(
        df, idx0, idx1, n_particles=n_particles, d=d
    )
    df.at[df.index[idx0], COL_LAVD] = result


def _calc_dra(
    df: pd.DataFrame, idx0: int, idx1: int, d: int, n_particles: int
) -> None:
    """Compute DRA (Dynamic Rotation Angle) — valid for 2-D flows only."""
    result = _dra_metric.compute(
        df, idx0, idx1, n_particles=n_particles, d=d
    )
    df.at[df.index[idx0], COL_DRA] = result


def _valid_window(df: pd.DataFrame, idx0: int, idx1: int) -> np.ndarray:
    """Return a boolean mask of particles valid across [idx0, idx1)."""
    relF_0 = df.iloc[idx0][COL_RELF]
    relF_end = df.iloc[idx1 - 1][COL_RELF]
    if relF_0 is None or relF_end is None:
        return np.zeros(relF_0.shape[2] if relF_0 is not None else 0, dtype=bool)
    return ~np.isnan(relF_0[0, 0, :]) & ~np.isnan(relF_end[0, 0, :])
