"""Tests for experimental library deformation regression."""

from __future__ import annotations

from math import comb

import numpy as np

from lgr import (
    BootstrapDeformationEstimator,
    ModelSelectionDeformationEstimator,
    PolynomialDeformationRegression,
    compute_lcs_metrics,
    fit_deformation,
)
from lgr.experimental.regression import (
    AnchoredGPDeformationRegression,
    LibraryDeformationRegression,
    PolynomialBasis,
    fit_anchored_gp_deformation,
    fit_library_deformation,
)
from lgr.regression import PseudoinverseRegression


def _affine_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0 = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [2.0, 0.5],
    ])
    F_true = np.array([[1.2, 0.3], [-0.1, 0.9]])
    translation = np.array([0.4, -0.2])
    x1 = x0 @ F_true.T + translation
    positions = np.stack([x0, x1], axis=1)
    times = np.array([0.0, 1.0])
    return positions, times, F_true


def _quadratic_map(
    x: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
) -> np.ndarray:
    return x @ F.T + 0.5 * np.einsum("na,nb,kab->nk", x, x, H)


def test_polynomial_basis_terms_are_degree_ascending() -> None:
    basis_2d = PolynomialBasis(order=2, dim=2)
    basis_3d = PolynomialBasis(order=2, dim=3)

    assert basis_2d.terms == (
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (0, 2),
    )
    assert basis_3d.terms == (
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (2, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (0, 2, 0),
        (0, 1, 1),
        (0, 0, 2),
    )
    assert len(basis_2d.terms) == comb(2 + 2, 2) - 1
    assert len(basis_3d.terms) == comb(3 + 2, 2) - 1
    assert (0, 0) not in basis_2d.terms


def test_order_one_library_regression_recovers_affine_map() -> None:
    rng = np.random.default_rng(42)
    F_true = np.array([[1.1, 0.2], [-0.1, 0.9]])
    X0 = rng.standard_normal((2, 20))
    X1 = F_true @ X0

    result = LibraryDeformationRegression(PolynomialBasis(order=1, dim=2))(X0, X1)
    pinv = PseudoinverseRegression()(X0, X1)

    assert result.valid
    np.testing.assert_allclose(result.F, F_true, atol=1e-12)
    np.testing.assert_allclose(result.F, pinv, atol=1e-12)
    assert result.hessian is None


def test_order_two_library_regression_recovers_hessian_with_scaling() -> None:
    x = np.array([
        [-1.0, -1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])
    F = np.array([[1.0, 0.2], [-0.3, 0.7]])
    H = np.zeros((2, 2, 2))
    H[0, 0, 0] = 0.4
    H[0, 0, 1] = H[0, 1, 0] = -0.2
    H[1, 1, 1] = 0.6
    y = _quadratic_map(x, F, H)

    result = LibraryDeformationRegression(PolynomialBasis(order=2, dim=2))(x.T, y.T)
    term_idx = {term: idx for idx, term in enumerate(result.basis_terms)}
    h = result.length_scale

    assert result.valid
    np.testing.assert_allclose(result.F, F, atol=1e-12)
    np.testing.assert_allclose(result.hessian, H, atol=1e-12)
    np.testing.assert_allclose(
        result.coefficients[:, term_idx[(1, 0)]] / h,
        F[:, 0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        2.0 * result.coefficients[:, term_idx[(2, 0)]] / h**2,
        H[:, 0, 0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.coefficients[:, term_idx[(1, 1)]] / h**2,
        H[:, 0, 1],
        atol=1e-12,
    )
    assert result.rms_residual < 1e-12


def test_rank_deficient_library_neighborhood_is_invalid() -> None:
    X0 = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    X1 = X0.copy()

    result = LibraryDeformationRegression(PolynomialBasis(order=1, dim=2))(X0, X1)

    assert not result.valid
    assert result.metadata["reason"] == "rank_deficient_design"


def test_regularization_rescues_rank_deficient_library_neighborhood() -> None:
    """Ridge must be able to fit a neighbourhood the unregularized solve rejects.

    The rank/condition gate has to be evaluated on the augmented system that
    `_solve_weighted_ridge` actually solves, otherwise `regularization` is dead
    code for exactly the degenerate neighbourhoods it exists to handle.
    """
    X0 = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    X1 = X0.copy()
    basis = PolynomialBasis(order=1, dim=2)

    unregularized = LibraryDeformationRegression(basis, regularization=0.0)(X0, X1)
    regularized = LibraryDeformationRegression(basis, regularization=1.0e-3)(X0, X1)

    assert not unregularized.valid
    assert regularized.valid
    assert np.all(np.isfinite(regularized.F))
    # The reported rank stays that of the raw neighbourhood geometry (collinear).
    assert regularized.metadata["rank"] == 1
    assert regularized.metadata["condition_number_includes_regularization"] is True


def test_fit_library_deformation_returns_higher_order_shapes_and_residuals() -> None:
    grid_x, grid_y = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])
    x0 = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    F = np.array([[1.0, 0.2], [-0.3, 0.7]])
    H = np.zeros((2, 2, 2))
    H[0, 0, 0] = 0.4
    H[0, 0, 1] = H[0, 1, 0] = -0.2
    H[1, 1, 1] = 0.6
    x1 = _quadratic_map(x0, F, H)
    positions = np.stack([x0, x1], axis=1)

    result = fit_library_deformation(positions, order=2, k_neighbors=8)
    errors = result.to_error_result()

    assert result.F.shape == (9, 1, 2, 2)
    assert result.coefficients.shape == (9, 1, 2, 5)
    assert result.hessian.shape == (9, 1, 2, 2, 2)
    assert result.condition_number.shape == (9, 1)
    assert result.length_scale.shape == (9, 1)
    assert np.all(result.valid)
    np.testing.assert_allclose(
        result.hessian[:, 0],
        np.broadcast_to(H, result.hessian[:, 0].shape),
        atol=1e-12,
    )
    assert np.nanmax(result.rms_residual) < 1e-12
    assert np.nanmax(errors.rms_residual) < 1e-12
    assert np.all(errors.valid)


def test_fit_library_deformation_one_particle_returns_invalid() -> None:
    positions = np.array([[[0.0, 0.0], [1.0, 1.0]]])

    result = fit_library_deformation(positions, order=1)

    assert result.F.shape == (1, 1, 2, 2)
    assert not result.valid[0, 0]


def test_anchored_gp_regression_interpolates_affine_neighborhood() -> None:
    points = 0.4 * np.array([
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
        [1.0, -1.0],
        [-1.0, -1.0],
    ])
    F_true = np.array([[1.2, 0.3], [-0.1, 0.9]])
    X0 = points.T
    X1 = (points @ F_true.T).T

    result = AnchoredGPDeformationRegression(
        kernel_length_scale=5.0,
        regularization=1e-10,
        length_scale="none",
    )(X0, X1)

    assert result.valid
    assert result.coefficients.shape == (2, 8)
    assert result.hessian.shape == (2, 2, 2)
    assert result.prediction_variance.shape == (8,)
    assert result.F_variance.shape == (2, 2)
    assert result.hessian_variance.shape == (2, 2, 2)
    assert np.all(np.isfinite(result.prediction_variance))
    assert np.all(result.prediction_variance >= 0.0)
    assert np.all(np.isfinite(result.F_variance))
    assert np.all(result.F_variance >= 0.0)
    assert np.all(np.isfinite(result.hessian_variance))
    assert np.all(result.hessian_variance >= 0.0)
    assert result.rms_residual < 1e-6
    np.testing.assert_allclose(result.F, F_true, atol=5e-3)


def test_fit_anchored_gp_deformation_returns_shapes_and_residuals() -> None:
    positions, times, _ = _affine_fixture()

    result = fit_anchored_gp_deformation(
        positions,
        times=times,
        k_neighbors=4,
        kernel_length_scale=10.0,
        regularization=1e-10,
    )
    errors = result.to_error_result()

    assert result.F.shape == (5, 1, 2, 2)
    assert result.coefficients.shape == (5, 1, 2, 4)
    assert result.hessian.shape == (5, 1, 2, 2, 2)
    assert result.condition_number.shape == (5, 1)
    assert result.length_scale.shape == (5, 1)
    assert result.prediction_variance.shape == (5, 1, 4)
    assert result.F_variance.shape == (5, 1, 2, 2)
    assert result.hessian_variance.shape == (5, 1, 2, 2, 2)
    assert np.all(result.valid)
    assert np.nanmin(result.prediction_variance) >= 0.0
    assert np.nanmin(result.F_variance) >= 0.0
    assert np.nanmin(result.hessian_variance) >= 0.0
    assert np.nanmax(result.rms_residual) < 1e-6
    assert np.all(errors.valid)


def test_library_deformation_converts_to_metrics_like_stable_affine_fit() -> None:
    positions, times, _ = _affine_fixture()

    library = fit_library_deformation(
        positions,
        times=times,
        order=1,
        k_neighbors=4,
    )
    stable = fit_deformation(positions, times=times, k_neighbors=4)

    library_metrics = compute_lcs_metrics(library.to_deformation_result())
    stable_metrics = compute_lcs_metrics(stable)

    assert np.all(library.valid)
    np.testing.assert_allclose(library.F, stable.F, atol=1e-12)
    np.testing.assert_allclose(library_metrics.ftle, stable_metrics.ftle, atol=1e-12)


def test_stable_polynomial_wrapper_works_in_array_fit_deformation() -> None:
    positions, times, F_true = _affine_fixture()

    result = fit_deformation(
        positions,
        times=times,
        k_neighbors=4,
        regression=PolynomialDeformationRegression(order=1),
    )

    assert np.all(result.valid)
    np.testing.assert_allclose(
        result.F[:, 0],
        np.broadcast_to(F_true, result.F[:, 0].shape),
        atol=1e-12,
    )


def test_bootstrap_deformation_estimator_is_seed_reproducible() -> None:
    rng = np.random.default_rng(123)
    F_true = np.array([[1.1, 0.2], [-0.1, 0.9]])
    X0 = rng.standard_normal((2, 18))
    X1 = F_true @ X0 + 1.0e-3 * rng.standard_normal((2, 18))
    base = PolynomialDeformationRegression(order=1)

    boot_a = BootstrapDeformationEstimator(
        base,
        n_samples=24,
        sample_size=0.75,
        random_state=7,
        min_valid_samples=4,
    )(X0, X1)
    boot_b = BootstrapDeformationEstimator(
        base,
        n_samples=24,
        sample_size=0.75,
        random_state=7,
        min_valid_samples=4,
    )(X0, X1)
    boot_c = BootstrapDeformationEstimator(
        base,
        n_samples=24,
        sample_size=0.75,
        random_state=8,
        min_valid_samples=4,
    )(X0, X1)

    assert boot_a.valid
    assert boot_a.valid_sample_count >= 4
    np.testing.assert_allclose(boot_a.F, F_true, atol=2e-3)
    np.testing.assert_allclose(boot_a.F, boot_b.F, atol=0.0)
    assert not np.array_equal(boot_a.sample_residuals, boot_c.sample_residuals)


def test_model_selection_selects_quadratic_over_linear_fixture() -> None:
    x = np.array([
        [-1.0, -1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [0.5, -0.5],
        [-0.5, 0.5],
        [0.25, 0.75],
    ])
    F = np.array([[1.0, 0.2], [-0.3, 0.7]])
    H = np.zeros((2, 2, 2))
    H[0, 0, 0] = 0.4
    H[0, 0, 1] = H[0, 1, 0] = -0.2
    H[1, 1, 1] = 0.6
    y = _quadratic_map(x, F, H)

    selected = ModelSelectionDeformationEstimator(
        candidate_models=("first_order", "polynomial_order_2"),
        validation_fraction=0.3,
        min_improvement=0.05,
        random_state=0,
    )(x.T, y.T)

    assert selected.valid
    assert selected.selected_model == "polynomial_order_2"
    np.testing.assert_allclose(selected.F, F, atol=1e-12)
    assert (
        selected.candidate_diagnostics["polynomial_order_2"]["validation_residual"]
        < selected.candidate_diagnostics["first_order"]["validation_residual"]
    )
