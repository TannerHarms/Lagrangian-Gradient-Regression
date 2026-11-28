"""Regression tests for mathematical conventions shared by paper and code."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from lgr.experimental.regression import (
    AnchoredGPDeformationRegression,
    PolynomialDeformationRegression,
    fit_anchored_gp_deformation,
)
from lgr.flows.integration import compose_deformation, ftle_gradient, ftle_hessian
from lgr.regression.batched import (
    batched_anchored_gp_deformation,
    batched_optimized_gp_deformation,
    batched_polynomial_deformation,
)


def test_ftle_derivatives_reject_a_degenerate_3d_leading_eigenvalue() -> None:
    """Only the gap from the largest to second-largest eigenvalue is relevant."""

    # C = F.T @ F has eigenvalues (0.0625, 4, 4): its full spectral
    # spread is large, but the leading eigenvalue is degenerate.
    F = np.diag([2.0, 2.0, 0.25])[None, :, :]
    H = np.zeros((1, 3, 3, 3))
    T = np.zeros((1, 3, 3, 3, 3))

    assert np.all(np.isnan(ftle_gradient(F, H, 1.0)))
    assert np.all(np.isnan(ftle_hessian(F, H, T, 1.0)))


def test_ftle_derivatives_support_a_one_dimensional_deformation() -> None:
    """The leading-gap guard has no competing eigenvalue in one dimension."""

    # F(x) = 2 + 0.4 x + 0.05 x^2 locally, so D^2 F = 0.1.
    F = np.array([[[2.0]]])
    H = np.array([[[[0.4]]]])
    T = np.array([[[[[0.1]]]]])

    gradient = ftle_gradient(F, H, 1.0)
    curvature = ftle_hessian(F, H, T, 1.0)
    # sigma(x) = log(F(x)) for a positive one-dimensional deformation.
    np.testing.assert_allclose(gradient, [[0.2]])
    np.testing.assert_allclose(curvature, [[[0.01]]])


def test_ftle_derivatives_allow_a_degenerate_nonleading_3d_eigenvalue() -> None:
    """A repeated lower eigenvalue does not make the leading direction ambiguous."""

    # C has eigenvalues (1, 1, 9), so the leading gap is 8 despite the
    # lower pair being degenerate.
    F = np.diag([3.0, 1.0, 1.0])[None, :, :]
    # F_01,x0 = F_00,x1 is the Hessian of a local map, so this exercises the
    # Hessian's coupling to a repeated *lower* eigenspace as well as its guard.
    H = np.zeros((1, 3, 3, 3))
    H[0, 0, 1, 0] = H[0, 0, 0, 1] = 0.2
    T = np.zeros((1, 3, 3, 3, 3))

    gradient = ftle_gradient(F, H, 1.0)
    curvature = ftle_hessian(F, H, T, 1.0)
    assert np.all(np.isfinite(gradient))
    assert np.all(np.isfinite(curvature))

    eps = 1.0e-6
    numeric = np.empty((1, 3, 3))
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = eps
        plus = ftle_gradient(F + H[..., axis] * eps, H, 1.0)
        minus = ftle_gradient(F - H[..., axis] * eps, H, 1.0)
        numeric[:, :, axis] = (plus - minus) / (2.0 * eps)
    np.testing.assert_allclose(curvature, numeric, rtol=2.0e-6, atol=2.0e-7)


def test_normalized_residual_uses_the_initial_rms_neighbourhood_radius() -> None:
    """rho-tilde is rho / h in both the batched and reference fitters."""

    initial = np.array(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [0.7, 0.5],
            [-0.4, 0.8],
            [0.6, -0.7],
            [-0.8, -0.4],
        ]
    )
    final = initial @ np.array([[1.6, 0.2], [-0.1, 0.8]]).T
    final += np.column_stack([0.15 * initial[:, 0] ** 2, -0.12 * initial[:, 1] ** 2])
    h = float(np.sqrt(np.mean(np.sum(initial**2, axis=1))))

    batched_fits = (
        batched_polynomial_deformation(initial[None], final[None], order=1),
        batched_anchored_gp_deformation(initial[None], final[None], ridge=1.0e-6),
    )
    for fit in batched_fits:
        assert bool(fit["valid"][0])
        assert fit["normalized_residual"][0] == pytest.approx(fit["residual"][0] / h)

    reference_fits = (
        PolynomialDeformationRegression(order=1)(initial.T, final.T),
        AnchoredGPDeformationRegression(regularization=1.0e-6)(initial.T, final.T),
    )
    for fit in reference_fits:
        assert fit.valid
        assert fit.normalized_residual == pytest.approx(fit.rms_residual / h)


def test_gp_public_defaults_use_the_linear_lgr_prior() -> None:
    initial = np.array(
        [[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.5, 0.5]]]
    )
    final = initial @ np.array([[1.2, 0.1], [-0.2, 0.9]]).T

    batched = batched_anchored_gp_deformation(initial, final)
    assert batched["prior_mean"] == "linear"
    assert AnchoredGPDeformationRegression().prior_mean == "linear"
    for function, parameter in (
        (batched_anchored_gp_deformation, "prior_mean"),
        (batched_optimized_gp_deformation, "prior_mean"),
        (fit_anchored_gp_deformation, "prior_mean"),
        (compose_deformation, "gp_prior_mean"),
    ):
        assert inspect.signature(function).parameters[parameter].default == "linear"


def test_composed_residual_is_invariant_under_a_change_of_length_units() -> None:
    """The reported horizon residual is the manuscript's rho/h metric."""

    rng = np.random.default_rng(31)
    p0 = rng.uniform(-0.7, 0.7, size=(72, 2))
    times = np.array([0.0, 0.2, 0.8, 1.7])
    positions = np.stack([
        np.column_stack([
            (1.0 + 0.12 * time) * p0[:, 0] + 0.09 * time * p0[:, 1] ** 2,
            (1.0 - 0.07 * time) * p0[:, 1] - 0.06 * time * p0[:, 0] ** 2,
        ])
        for time in times
    ], axis=1)

    base = compose_deformation(positions, times, order=1, k_neighbors=10)
    rescaled = compose_deformation(13.0 * positions, times, order=1, k_neighbors=10)
    valid = base.valid & rescaled.valid
    assert np.any(valid)
    np.testing.assert_allclose(
        base.integrated_residual[valid], rescaled.integrated_residual[valid],
        rtol=2.0e-11, atol=2.0e-12,
    )
    # The legacy mean remains dimensional by design, which makes the contrast
    # with the reported dimensionless integrated residual explicit.
    np.testing.assert_allclose(
        rescaled.mean_residual[valid], 13.0 * base.mean_residual[valid],
        rtol=2.0e-11, atol=2.0e-12,
    )
