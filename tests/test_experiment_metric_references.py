"""Reference checks for experiment FTLE and LAVD outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lgr.experiments import (
    generate_dataset_from_config,
    load_results,
    run_lgr_experiment_from_config,
)
from lgr.experiments.evaluate import (
    _compute_analytic_vorticity,
    _compute_lavd,
)


def test_lavd_is_zero_for_spatially_uniform_vorticity() -> None:
    vorticity = np.full((5, 4), 2.0)
    valid = np.ones((5, 4), dtype=bool)
    dt = np.array([0.1, 0.2, 0.3, 0.4])

    lavd = _compute_lavd(vorticity, valid, dt, window=(0, 4))

    assert np.allclose(lavd, 0.0)


def test_double_gyre_lavd_uses_analytic_vorticity_reference(tmp_path: Path) -> None:
    dataset = generate_dataset_from_config(
        {
            "flow": "double_gyre",
            "mode": "gridded",
            "n_particles": 7,
            "time_count": 16,
            "time_span": [0.0, 1.0],
            "integrator": {"n_jobs": 1},
        },
        tmp_path / "datasets",
    )
    result = run_lgr_experiment_from_config(
        {
            "k_neighbors": 8,
            "metrics": ["lavd", "vort"],
            "finite_time": {"start_time": 0.0, "duration": 1.0},
            "name": "reference_check",
            "regression": {"name": "pseudoinverse", "regularization": None},
        },
        dataset.npz_path,
        tmp_path / "results",
    )
    loaded = load_results(result.npz_path)
    reference_vorticity, reference_valid = _compute_analytic_vorticity(dataset)
    reference_lavd = _compute_lavd(
        reference_vorticity,
        reference_valid,
        loaded.arrays["dt"],
        window=(0, loaded.arrays["dt"].shape[0]),
    )

    assert loaded.metadata["vorticity"]["source"] == "analytic"
    assert np.nanmax(loaded.arrays["lavd"]) < 3.0
    np.testing.assert_allclose(loaded.arrays["vorticity"], reference_vorticity)
    np.testing.assert_allclose(loaded.arrays["lavd"], reference_lavd)


def test_finite_time_ftle_matches_exact_affine_reference(tmp_path: Path) -> None:
    dataset = generate_dataset_from_config(
        {
            "case": "linear3d",
            "dataset_id": "linear3d_ftle_reference",
            "layout": "random",
            "particle_count": 30,
            "seed": 0,
            "time_count": 5,
            "time_span": [0.0, 1.0],
        },
        tmp_path / "datasets",
    )
    result = run_lgr_experiment_from_config(
        {
            "k_neighbors": 8,
            "metrics": ["ftle"],
            "finite_time": {"start_time": 0.0, "duration": 1.0},
            "name": "reference_check",
            "regression": {"name": "pseudoinverse", "regularization": None},
        },
        dataset.npz_path,
        tmp_path / "results",
    )
    loaded = load_results(result.npz_path)
    F_step = dataset.arrays["reference_gradient"]
    F_total = np.linalg.matrix_power(F_step, dataset.arrays["times"].size - 1)
    expected = np.log(np.linalg.eigvalsh(F_total.T @ F_total)[-1]) / 2.0

    assert np.all(np.isfinite(loaded.arrays["ftle"]))
    np.testing.assert_allclose(loaded.arrays["ftle"], expected, atol=1e-12)
