"""Regression tests for the correctness fixes in review phase 1.

Each test pins a specific defect so it cannot come back silently. Where the
old behaviour was numerically wrong rather than merely mislabelled, the test
checks the *value*, not just the shape.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from lgr.array_api import as_trajectory_data, _select_time_indices
from lgr.core.dataframe import COL_L, COL_RELF
from lgr.experiments.nonlinear_benchmark import (
    _anchored_kernel,
    _anchored_kernel_d1_at_zero,
)
from lgr.metrics.divergence import DivergenceMetric
from lgr.metrics.vorticity import VorticityMetric
from lgr.regression.base import solve_weighted_ridge
from lgr.regression.epanechnikov import EpanechnikovRegression
from lgr.regression.gaussian import GaussianKernelRegression
from lgr.regression.gpr import GPRegression
from lgr.regression.lowess import LOWESSRegression


# ---------------------------------------------------------------------------
# compute_det_F must not write through its transposed view
# ---------------------------------------------------------------------------


def _relf_frame(n_particles: int, d: int, n_invalid: int) -> pd.DataFrame:
    relF = np.broadcast_to(np.eye(d)[:, :, None], (d, d, n_particles)).copy()
    relF[:, :, :n_invalid] = np.nan
    return pd.DataFrame({
        "time": [0.0, 1.0, 2.0],
        COL_RELF: [relF.copy(), relF.copy(), relF.copy()],
    })


def test_compute_det_f_does_not_mutate_the_dataframe() -> None:
    """`np.transpose` returns a view; the NaN fill must not reach the caller.

    Writing through it replaced failed fits with the identity inside the
    stored ``relF``, so every metric computed afterwards silently read "no
    deformation" where the estimate had actually failed.
    """

    df = _relf_frame(n_particles=5, d=2, n_invalid=2)
    before = [row.copy() for row in df[COL_RELF]]

    DivergenceMetric.compute_det_F(df, 0, 2, 5, 2)

    for original, stored in zip(before, df[COL_RELF]):
        np.testing.assert_array_equal(np.isnan(original), np.isnan(stored))
        np.testing.assert_allclose(
            np.nan_to_num(original), np.nan_to_num(stored), rtol=0, atol=0
        )


def test_compute_det_f_still_returns_unit_determinants() -> None:
    df = _relf_frame(n_particles=4, d=2, n_invalid=1)
    dets = DivergenceMetric.compute_det_F(df, 0, 2, 4, 2)
    np.testing.assert_allclose(dets, np.ones(4))


# ---------------------------------------------------------------------------
# start_time is a time; start_index is an index
# ---------------------------------------------------------------------------


def _traj(times: np.ndarray):
    rng = np.random.default_rng(0)
    return as_trajectory_data(rng.normal(size=(4, times.size, 2)), times)


def test_integer_start_time_is_a_time_not_an_index() -> None:
    """`end_time=5` used to mean row 5; it now means t = 5.0.

    On ``linspace(0, 5, 11)`` the old overload silently returned the window
    ending at t = 2.5 for an ``int`` and t = 5.0 for a ``float``.
    """

    traj = _traj(np.linspace(0.0, 5.0, 11))
    from_int = _select_time_indices(traj, 0, 5)
    from_float = _select_time_indices(traj, 0.0, 5.0)
    assert from_int == from_float == ((0, 10),)


def test_missing_time_value_raises_and_points_at_the_index_keywords() -> None:
    traj = _traj(np.linspace(0.0, 5.0, 11))
    with pytest.raises(ValueError, match="start_index/end_index"):
        _select_time_indices(traj, 0.0, 4.2)


def test_index_window_selects_rows() -> None:
    traj = _traj(np.linspace(0.0, 5.0, 11))
    assert _select_time_indices(traj, None, None, start_index=0, end_index=5) == ((0, 5),)
    assert _select_time_indices(traj, None, None, start_index=0, end_index=-1) == ((0, 10),)


def test_time_and_index_windows_are_mutually_exclusive() -> None:
    traj = _traj(np.linspace(0.0, 5.0, 11))
    with pytest.raises(ValueError, match="not both"):
        _select_time_indices(traj, 0.0, 5.0, start_index=0, end_index=5)


def test_index_window_bounds_are_checked() -> None:
    traj = _traj(np.linspace(0.0, 5.0, 11))
    with pytest.raises(ValueError, match="out of bounds"):
        _select_time_indices(traj, None, None, start_index=0, end_index=99)


# ---------------------------------------------------------------------------
# Spherical vorticity carries the curvature term
# ---------------------------------------------------------------------------


def _spherical_frame(lat_deg: float, lon_rate: float, L: np.ndarray) -> pd.DataFrame:
    n = 3
    positions0 = np.column_stack([np.full(n, 10.0), np.full(n, lat_deg)])
    positions1 = positions0 + np.column_stack([np.full(n, lon_rate), np.zeros(n)])
    return pd.DataFrame({
        "time": [0.0, 1.0],
        "positions": [positions0, positions1],
        COL_L: [np.broadcast_to(L[:, :, None], (2, 2, n)).copy(), None],
    })


def test_spherical_vorticity_includes_the_metric_term() -> None:
    """zeta = L10/cos(phi) - cos(phi) L01 + 2 sin(phi) dlambda/dt (radians).

    The third term comes from d/dphi(cos^2 phi) and was missing entirely, so
    the reported vorticity was wrong away from the equator whenever tracers
    had any zonal drift.
    """

    lat_deg, lon_rate = 45.0, 0.5   # deg, deg/day
    L = np.array([[0.01, -0.02], [0.03, -0.01]])
    df = _spherical_frame(lat_deg, lon_rate, L)

    got = VorticityMetric().compute(df, 0, 0, n_particles=3, d=2, spherical=True)

    lat = math.radians(lat_deg)
    expected = (
        L[1, 0] / math.cos(lat)
        - math.cos(lat) * L[0, 1]
        + 2.0 * math.sin(lat) * math.radians(lon_rate)
    )
    np.testing.assert_allclose(np.atleast_1d(got), np.full(3, expected), rtol=1e-12)


def test_spherical_vorticity_curvature_term_vanishes_at_the_equator() -> None:
    L = np.array([[0.01, -0.02], [0.03, -0.01]])
    df = _spherical_frame(0.0, 0.5, L)
    got = np.atleast_1d(
        VorticityMetric().compute(df, 0, 0, n_particles=3, d=2, spherical=True)
    )
    np.testing.assert_allclose(got, np.full(3, L[1, 0] - L[0, 1]), rtol=1e-12)


def test_spherical_vorticity_unwraps_the_dateline() -> None:
    """A 179.9 -> -179.9 step is a small drift, not a 360 deg jump."""

    lat_deg = 30.0
    L = np.array([[0.01, -0.02], [0.03, -0.01]])
    n = 2
    p0 = np.column_stack([np.full(n, 179.9), np.full(n, lat_deg)])
    p1 = np.column_stack([np.full(n, -179.9), np.full(n, lat_deg)])
    df = pd.DataFrame({
        "time": [0.0, 1.0],
        "positions": [p0, p1],
        COL_L: [np.broadcast_to(L[:, :, None], (2, 2, n)).copy(), None],
    })

    got = np.atleast_1d(
        VorticityMetric().compute(df, 0, 0, n_particles=n, d=2, spherical=True)
    )
    lat = math.radians(lat_deg)
    expected = (
        L[1, 0] / math.cos(lat)
        - math.cos(lat) * L[0, 1]
        + 2.0 * math.sin(lat) * math.radians(0.2)
    )
    np.testing.assert_allclose(got, np.full(n, expected), rtol=1e-9)


# ---------------------------------------------------------------------------
# Weighting kernels apply the kernel they are named after
# ---------------------------------------------------------------------------


@pytest.fixture
def cloud() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    X0 = rng.normal(size=(2, 24)) * 0.2
    A = np.array([[1.3, 0.42], [-0.24, 0.83]])
    X1 = A @ X0
    return X0, X1


def test_gaussian_weight_is_the_kernel_not_its_square(cloud) -> None:
    """`sigma` must be the bandwidth that is actually applied.

    The weight used to be ``exp(-r^2/sigma^2)``, an effective bandwidth of
    ``sigma/sqrt(2)``, plus an undocumented ``1e-5`` floor.
    """

    X0, X1 = cloud
    sigma = 0.15
    weights = np.exp(-np.linalg.norm(X0, axis=0) ** 2 / (2 * sigma**2))
    np.testing.assert_allclose(
        GaussianKernelRegression(sigma=sigma)(X0, X1),
        solve_weighted_ridge(X0, X1, weights),
        rtol=1e-10,
    )


def test_epanechnikov_is_epanechnikov_not_biweight(cloud) -> None:
    X0, X1 = cloud
    h = 0.5
    u = np.linalg.norm(X0, axis=0) / h
    weights = np.maximum(0.0, 1.0 - u**2)
    np.testing.assert_allclose(
        EpanechnikovRegression(bandwidth=h)(X0, X1),
        solve_weighted_ridge(X0, X1, weights),
        rtol=1e-10,
    )


def test_lowess_weight_is_the_tricube(cloud) -> None:
    X0, X1 = cloud
    norms = np.linalg.norm(X0, axis=0)
    u = np.clip(norms / float(np.max(norms)), 0.0, 1.0)
    weights = np.maximum((1.0 - u**3) ** 3, 1e-10)
    np.testing.assert_allclose(
        LOWESSRegression()(X0, X1),
        solve_weighted_ridge(X0, X1, weights),
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    "kernel",
    [
        GaussianKernelRegression(sigma=0.4),
        EpanechnikovRegression(bandwidth=2.0),
        LOWESSRegression(),
    ],
)
def test_weighting_kernels_still_recover_an_affine_map(kernel, cloud) -> None:
    """Reweighting must not disturb exactness on a noiseless affine map."""

    X0, X1 = cloud
    np.testing.assert_allclose(
        kernel(X0, X1), np.array([[1.3, 0.42], [-0.24, 0.83]]), atol=1e-10
    )


def test_solve_weighted_ridge_falls_back_when_every_weight_vanishes() -> None:
    rng = np.random.default_rng(1)
    X0 = rng.normal(size=(2, 10))
    A = np.array([[1.1, 0.0], [0.3, 0.9]])
    F = solve_weighted_ridge(X0, A @ X0, np.zeros(10))
    np.testing.assert_allclose(F, A, atol=1e-10)


# ---------------------------------------------------------------------------
# GPRegression posterior covariance is the weighted sandwich
# ---------------------------------------------------------------------------


def test_gpr_posterior_covariance_matches_monte_carlo() -> None:
    """Cov(row) = sigma_n^2 B^-1 (X0 K^2 X0^T) B^-1.

    The old ``sigma_n^2 B^-1`` is the *unweighted* form, so it was wrong for
    every kernel in this subpackage -- all of which are weighted.
    """

    rng = np.random.default_rng(11)
    d, M = 2, 40
    # Anisotropic cloud: an isotropic one hides the difference.
    X0 = (rng.normal(size=(d, M)) * np.array([[1.0], [0.25]]))
    A = np.array([[1.2, 0.3], [-0.4, 0.9]])
    noise = 3.0e-2

    gpr = GPRegression(length_scale=1.0, noise_variance=noise**2)
    gpr(X0, A @ X0)
    predicted = gpr.posterior_covariance[:d, :d]      # first row block

    draws = 20000
    rows = np.empty((draws, d))
    for i in range(draws):
        X1 = A @ X0 + rng.normal(scale=noise, size=(d, M))
        rows[i] = gpr(X0, X1)[0]
    empirical = np.cov(rows.T)

    scale = float(np.max(np.abs(empirical)))
    np.testing.assert_allclose(predicted, empirical, atol=0.12 * scale)


def test_gpr_posterior_covariance_is_symmetric_psd() -> None:
    rng = np.random.default_rng(5)
    X0 = rng.normal(size=(2, 15))
    gpr = GPRegression(length_scale=0.8, noise_variance=1e-4)
    gpr(X0, rng.normal(size=(2, 15)))
    cov = gpr.posterior_covariance
    np.testing.assert_allclose(cov, cov.T, atol=1e-14)
    assert np.min(np.linalg.eigvalsh(cov)) > -1e-12


# ---------------------------------------------------------------------------
# The optimized GP extracts its gradient analytically
# ---------------------------------------------------------------------------


_KERNELS = [
    {"type": "rbf", "length_scale": 0.8},
    {"type": "rbf", "length_scale": 2.0, "signal_variance": 1.7},
    {"type": "matern32", "length_scale": 1.3},
    {"type": "matern52", "length_scale": 0.6},
    {"type": "rational_quadratic", "length_scale": 1.1, "alpha": 0.5},
    {"type": "rational_quadratic", "length_scale": 0.9, "alpha": 2.0},
    {"type": "polynomial", "degree": 2, "length_scale": 1.0},
    {"type": "polynomial", "degree": 3, "length_scale": 1.4, "signal_variance": 0.6},
]


@pytest.mark.parametrize("kernel", _KERNELS, ids=lambda k: k["type"])
@pytest.mark.parametrize("dim", [2, 3])
def test_anchored_kernel_d1_at_zero_matches_central_differences(kernel, dim) -> None:
    """Finite differences belong in the test, not in the estimator."""

    rng = np.random.default_rng(0)
    centers = rng.normal(size=(7, dim)) * 0.7
    analytic = _anchored_kernel_d1_at_zero(centers, kernel=kernel)

    step = 1.0e-6
    fd = np.empty_like(analytic)
    for axis in range(dim):
        delta = np.zeros((1, dim))
        delta[0, axis] = step
        plus = _anchored_kernel(delta, centers, kernel=kernel)[0]
        minus = _anchored_kernel(-delta, centers, kernel=kernel)[0]
        fd[:, axis] = (plus - minus) / (2.0 * step)

    np.testing.assert_allclose(analytic, fd, rtol=2e-6, atol=1e-9)


def test_optimized_gp_gradient_is_dimension_general() -> None:
    """The finite-difference version was hard-coded to 2D."""

    from lgr.experiments.nonlinear_benchmark import _gp_model_gradient

    rng = np.random.default_rng(2)
    dim = 3
    centers = rng.normal(size=(9, dim)) * 0.5
    model = {
        "valid": True,
        "h": 0.4,
        "centers": centers,
        "alpha": rng.normal(size=(9, dim)),
        "kernel": {"type": "rbf", "length_scale": 1.0},
    }
    F = _gp_model_gradient(model)
    assert F is not None and F.shape == (dim, dim)
