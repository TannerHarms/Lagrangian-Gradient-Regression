"""Full positive-semidefinite neighbourhood weights.

The historical API accepted a vector of independent neighbour weights.  These
tests pin the strictly broader interpretation ``W >= 0``: off-diagonal terms
must affect both fitting and residuals, while a diagonal W remains equivalent
to the old vector input.
"""

from __future__ import annotations

import numpy as np
import pytest

from lgr.experimental.regression import (
    AnchoredGPDeformationRegression,
    PolynomialDeformationRegression,
    fit_anchored_gp_deformation,
    fit_library_deformation,
)
from lgr.regression.base import solve_weighted_ridge
from lgr.regression.batched import (
    batched_anchored_gp_deformation,
    batched_optimized_gp_deformation,
    batched_polynomial_deformation,
)
from lgr.regression.weights import (
    neighbourhood_weight_matrix,
    validate_psd_weight_matrix,
    weight_matrix_effective_sample_size,
)


def _cloud_and_target(k: int = 18, seed: int = 12) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cloud = rng.normal(scale=0.25, size=(k, 2))
    linear = np.array([[1.25, -0.18], [0.32, 0.86]])
    target = cloud @ linear.T
    target[:, 0] += 0.20 * cloud[:, 0] ** 2 - 0.08 * cloud[:, 1] ** 2
    target[:, 1] += 0.14 * cloud[:, 0] * cloud[:, 1]
    return cloud, target


def _full_psd(k: int, seed: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    orthogonal, _ = np.linalg.qr(rng.normal(size=(k, k)))
    eigenvalues = np.linspace(0.6, 1.4, k)
    return (orthogonal * eigenvalues) @ orthogonal.T


def test_full_psd_weight_matrix_is_retained_and_has_spectral_effective_size() -> None:
    cloud, _ = _cloud_and_target()
    W = _full_psd(len(cloud))
    actual = neighbourhood_weight_matrix(cloud, W)
    np.testing.assert_allclose(actual, W, atol=1e-12)

    expected = np.trace(W) ** 2 / np.trace(W @ W)
    assert weight_matrix_effective_sample_size(W) == pytest.approx(expected)


def test_roundoff_repair_returns_the_matrix_not_its_square_root() -> None:
    """A singular PSD matrix with -1e-16 eigenvalues must come back as itself."""

    rng = np.random.default_rng(0)
    orthogonal, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    scales = np.linspace(0.5, 4.0, 6)
    W = (orthogonal[:, :6] * scales) @ orthogonal[:, :6].T
    assert np.linalg.eigvalsh(W).min() < 0.0  # roundoff makes the repair run

    repaired = validate_psd_weight_matrix(W)
    np.testing.assert_allclose(repaired, W, atol=1e-12)
    assert np.linalg.eigvalsh(repaired).min() > -1e-12


def test_indefinite_weight_matrix_is_rejected() -> None:
    cloud, _ = _cloud_and_target()
    W = np.eye(len(cloud))
    W[0, 1] = W[1, 0] = 2.0
    with pytest.raises(ValueError, match="positive semidefinite"):
        neighbourhood_weight_matrix(cloud, W)


def test_first_order_closed_form_accepts_a_full_psd_weight_matrix() -> None:
    rng = np.random.default_rng(2)
    X0 = rng.normal(size=(2, 14))
    X1 = np.array([[1.1, 0.3], [-0.2, 0.85]]) @ X0
    W = _full_psd(X0.shape[1])
    ridge = 1.0e-4

    actual = solve_weighted_ridge(X0, X1, W, ridge)
    expected = X1 @ W @ X0.T @ np.linalg.inv(
        X0 @ W @ X0.T + ridge * X0.shape[1] * np.eye(X0.shape[0])
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_full_psd_polynomial_fit_and_residual_match_batched_implementation() -> None:
    cloud, target = _cloud_and_target()
    W = _full_psd(len(cloud))

    reference = PolynomialDeformationRegression(order=2, weights=W)(cloud.T, target.T)
    batched = batched_polynomial_deformation(
        cloud[None], target[None], order=2, weight_kernel=W
    )

    assert reference.valid and bool(batched["valid"][0])
    np.testing.assert_allclose(batched["F"][0], reference.F, rtol=1e-9, atol=1e-11)
    assert batched["residual"][0] == pytest.approx(reference.rms_residual, rel=1e-9)

    residuals = reference.residual_vectors
    expected_rms = np.sqrt(np.einsum("id,ij,jd->", residuals, W, residuals) / np.trace(W))
    assert reference.rms_residual == pytest.approx(expected_rms, rel=1e-12)
    np.testing.assert_allclose(batched["weight_matrix"][0], W)


def test_diagonal_matrix_keeps_the_vector_weight_result() -> None:
    cloud, target = _cloud_and_target()
    vector = np.linspace(0.4, 1.4, len(cloud))

    from_vector = PolynomialDeformationRegression(order=2, weights=vector)(
        cloud.T, target.T
    )
    from_matrix = PolynomialDeformationRegression(order=2, weights=np.diag(vector))(
        cloud.T, target.T
    )

    assert from_vector.valid and from_matrix.valid
    np.testing.assert_allclose(from_matrix.F, from_vector.F, rtol=1e-11, atol=1e-12)
    assert from_matrix.rms_residual == pytest.approx(
        from_vector.rms_residual, rel=1e-12
    )


def test_singular_psd_weight_matrix_is_supported_when_it_has_enough_rank() -> None:
    cloud, target = _cloud_and_target()
    rng = np.random.default_rng(3)
    orthogonal, _ = np.linalg.qr(rng.normal(size=(len(cloud), len(cloud))))
    W = orthogonal[:, :8] @ orthogonal[:, :8].T

    fit = PolynomialDeformationRegression(order=1, weights=W)(cloud.T, target.T)
    assert fit.valid
    assert np.isfinite(fit.rms_residual)
    assert fit.neighbor_count == pytest.approx(8.0)


def test_gp_accepts_a_singular_psd_weight_matrix_with_positive_ridge() -> None:
    cloud, target = _cloud_and_target()
    rng = np.random.default_rng(13)
    orthogonal, _ = np.linalg.qr(rng.normal(size=(len(cloud), len(cloud))))
    W = orthogonal[:, :8] @ orthogonal[:, :8].T

    fit = AnchoredGPDeformationRegression(
        weights=W,
        regularization=1.0e-5,
        prior_mean="zero",
        compute_hessian=False,
        compute_uncertainty=True,
    )(cloud.T, target.T)

    assert fit.valid
    assert np.isfinite(fit.rms_residual)
    assert fit.F_variance is not None
    assert np.all(np.isfinite(fit.F_variance))


def test_full_psd_gp_matches_batched_and_has_finite_uncertainty() -> None:
    cloud, target = _cloud_and_target()
    W = _full_psd(len(cloud))
    kwargs = dict(
        kernel_length_scale=1.0,
        regularization=1.0e-5,
        prior_mean="identity",
        compute_hessian=True,
        compute_uncertainty=True,
    )
    reference = AnchoredGPDeformationRegression(weights=W, **kwargs)(cloud.T, target.T)
    batched = batched_anchored_gp_deformation(
        cloud[None],
        target[None],
        kernel_length_scale=1.0,
        ridge=1.0e-5,
        prior_mean="identity",
        weight_kernel=W,
        jet_order=2,
    )

    assert reference.valid and bool(batched["valid"][0])
    np.testing.assert_allclose(batched["F"][0], reference.F, rtol=1e-8, atol=1e-10)
    assert batched["residual"][0] == pytest.approx(reference.rms_residual, rel=1e-8)
    assert reference.F_variance is not None
    assert np.all(np.isfinite(reference.F_variance))


def test_array_level_polynomial_api_passes_a_full_weight_matrix_to_batched_fits() -> None:
    rng = np.random.default_rng(6)
    positions = np.cumsum(rng.normal(scale=0.05, size=(30, 4, 2)), axis=1)
    W = _full_psd(8)

    result = fit_library_deformation(
        positions,
        order=1,
        k_neighbors=8,
        weights=W,
    )

    assert result.metadata["weights"] == "precomputed_matrix"
    assert np.any(result.valid)


def test_array_level_gp_api_accepts_a_full_weight_matrix() -> None:
    rng = np.random.default_rng(9)
    positions = np.cumsum(rng.normal(scale=0.04, size=(30, 4, 2)), axis=1)
    W = _full_psd(8)

    result = fit_anchored_gp_deformation(
        positions,
        k_neighbors=8,
        weights=W,
        prior_mean="identity",
        regularization=1.0e-5,
        compute_hessian=False,
    )

    assert result.metadata["weights"] == "precomputed_matrix"
    assert np.any(result.valid)


def test_optimized_gp_restricts_a_full_weight_matrix_to_its_training_subset() -> None:
    cloud, target = _cloud_and_target()
    W = _full_psd(len(cloud))
    result = batched_optimized_gp_deformation(
        np.repeat(cloud[None], 2, axis=0),
        np.repeat(target[None], 2, axis=0),
        candidates=(("rbf", 1.0, 1.0e-5),),
        prior_mean="identity",
        weight_kernel=W,
    )

    assert result["valid"].all()
