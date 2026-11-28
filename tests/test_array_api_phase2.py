"""Phase 2 hardening tests for the array-first API."""

from __future__ import annotations

import numpy as np
import pytest

from lgr import (
    Particle,
    as_trajectory_data,
    build_knn_neighbors,
    compute_lcs_metrics,
    fit_deformation,
    fit_deformation_from_dataframe,
    generate_dataframe,
    neighbors_from_dataframe,
    trajectory_data_from_dataframe,
)
from lgr.array_api import DeformationResult


def _three_time_affine_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0 = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [2.0, 0.5],
    ])
    F_true = np.array([[1.1, 0.2], [-0.1, 0.95]])
    translation = np.array([0.25, -0.15])
    x1 = x0 @ F_true.T + translation
    x2 = x1 @ F_true.T + translation
    positions = np.stack([x0, x1, x2], axis=1)
    times = np.array([0.0, 1.0, 2.0])
    return positions, times, F_true


def test_build_knn_neighbors_excludes_missing_interval_observations() -> None:
    positions, times, _ = _three_time_affine_fixture()
    mask = np.ones(positions.shape[:2], dtype=bool)
    mask[4, 1] = False

    neighbors = build_knn_neighbors(positions, times=times, observed_mask=mask, k=4)

    assert neighbors.indices.shape == (5, 2, 4)
    assert not neighbors.mask[4, 0].any()
    assert not np.any(neighbors.indices[:, 0][neighbors.mask[:, 0]] == 4)
    assert not neighbors.mask[4, 1].any()


def test_fit_deformation_sparse_mask_marks_only_usable_intervals_valid() -> None:
    positions, times, F_true = _three_time_affine_fixture()
    mask = np.ones(positions.shape[:2], dtype=bool)
    mask[4, 1] = False

    result = fit_deformation(positions, times=times, observed_mask=mask, k_neighbors=4)

    assert result.valid.shape == (5, 2)
    assert not result.valid[4, 0]
    assert not np.any(result.neighbor_indices[:, 0][result.neighbor_mask[:, 0]] == 4)
    assert np.allclose(result.F[result.valid], F_true, atol=1e-12)


def test_build_knn_neighbors_truncates_when_k_exceeds_candidates() -> None:
    positions, times, _ = _three_time_affine_fixture()

    neighbors = build_knn_neighbors(positions, times=times, k=10)

    assert neighbors.indices.shape == (5, 2, 10)
    assert np.all(neighbors.mask.sum(axis=2) == 4)
    assert np.all(neighbors.indices[~neighbors.mask] == -1)


def test_fit_deformation_one_particle_returns_invalid_without_crashing() -> None:
    positions = np.zeros((1, 2, 2))

    result = fit_deformation(positions)

    assert result.F.shape == (1, 1, 2, 2)
    assert not result.valid.any()


def test_compute_lcs_metrics_handles_invalid_nan_deformations() -> None:
    deformation = DeformationResult(
        F=np.full((2, 1, 2, 2), np.nan),
        valid=np.array([[False], [False]]),
        time_start=np.array([0.0]),
        time_end=np.array([1.0]),
        dt=np.array([1.0]),
        time_indices=((0, 1),),
        neighbor_indices=np.full((2, 1, 1), -1),
        neighbor_mask=np.zeros((2, 1, 1), dtype=bool),
    )

    metrics = compute_lcs_metrics(deformation)

    assert not metrics.valid.any()
    assert np.all(np.isnan(metrics.ftle))
    assert np.all(np.isnan(metrics.cauchy_green))


def test_build_knn_neighbors_rejects_out_of_bounds_time_indices() -> None:
    positions, times, _ = _three_time_affine_fixture()

    with pytest.raises(ValueError, match="out-of-bounds"):
        build_knn_neighbors(positions, times=times, k=2, time_indices=((0, 3),))


def test_dataframe_adapters_preserve_positions_neighbors_and_affine_fit() -> None:
    positions, times, F_true = _three_time_affine_fixture()
    particles = [
        Particle(position=positions[i], time=times, index=i)
        for i in range(positions.shape[0])
    ]
    df = generate_dataframe(particles, k_neighbours=4)

    trajectory = trajectory_data_from_dataframe(df)
    neighbors = neighbors_from_dataframe(df)
    result = fit_deformation_from_dataframe(df)

    assert trajectory.positions.shape == positions.shape
    assert np.allclose(trajectory.positions, positions)
    assert trajectory.observed_mask.all()
    assert neighbors.indices.shape == (5, 2, 4)
    assert np.all(result.valid)
    assert np.allclose(result.F, F_true, atol=1e-12)
    assert result.metadata["source"] == "dataframe"


def test_as_trajectory_data_masks_nonfinite_positions_even_when_observed() -> None:
    positions, times, _ = _three_time_affine_fixture()
    positions[2, 1] = np.nan
    observed_mask = np.ones(positions.shape[:2], dtype=bool)

    trajectory = as_trajectory_data(positions, times, observed_mask)

    assert not trajectory.observed_mask[2, 1]
