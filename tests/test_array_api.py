"""Tests for the array-first compute API."""

from __future__ import annotations

import numpy as np

from lgr import (
    as_trajectory_data,
    compute_lcs_metrics,
    estimate_error,
    fit_deformation,
)


def _affine_fixture(noise_scale: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    if noise_scale:
        rng = np.random.default_rng(123)
        x1 = x1 + noise_scale * rng.normal(size=x1.shape)
    positions = np.stack([x0, x1], axis=1)
    times = np.array([0.0, 1.0])
    return positions, times, F_true


def test_fit_deformation_recovers_affine_map() -> None:
    positions, times, F_true = _affine_fixture()

    result = fit_deformation(positions, times=times, k_neighbors=4)

    assert result.F.shape == (5, 1, 2, 2)
    assert np.all(result.valid)
    assert np.allclose(result.F[:, 0], F_true, atol=1e-12)


def test_compute_lcs_metrics_matches_affine_ftle() -> None:
    positions, times, F_true = _affine_fixture()
    deformation = fit_deformation(positions, times=times, k_neighbors=4)

    metrics = compute_lcs_metrics(deformation)

    C_true = F_true.T @ F_true
    lam_max = np.linalg.eigvalsh(C_true)[-1]
    ftle_true = np.log(lam_max) / 2.0
    assert metrics.cauchy_green.shape == (5, 1, 2, 2)
    assert np.all(metrics.valid)
    assert np.allclose(metrics.cauchy_green[:, 0], C_true, atol=1e-12)
    assert np.allclose(metrics.ftle[:, 0], ftle_true, atol=1e-12)


def test_residual_error_zero_for_exact_affine_map() -> None:
    positions, times, _ = _affine_fixture()
    deformation = fit_deformation(positions, times=times, k_neighbors=4)

    error = estimate_error(deformation, keep_residual_vectors=True)

    assert np.all(error.valid)
    assert np.nanmax(error.rms_residual) < 1e-12
    assert error.residual_vectors.shape == (5, 1, 4, 2)
    assert np.all(error.residual_distribution["count"] == 4)


def test_residual_error_increases_with_injected_noise() -> None:
    exact_positions, times, _ = _affine_fixture()
    deformation = fit_deformation(exact_positions, times=times, k_neighbors=4)

    low_noise_positions, _, _ = _affine_fixture(noise_scale=0.01)
    high_noise_positions, _, _ = _affine_fixture(noise_scale=0.1)

    low_error = estimate_error(
        deformation,
        as_trajectory_data(low_noise_positions, times),
    )
    high_error = estimate_error(
        deformation,
        as_trajectory_data(high_noise_positions, times),
    )

    assert np.nanmean(high_error.rms_residual) > np.nanmean(low_error.rms_residual)
