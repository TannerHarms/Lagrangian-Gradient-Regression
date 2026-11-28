"""Tests for experiment dataset, evaluation, and figure artifacts."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from lgr.experiments import (
    generate_dataset_from_config,
    load_dataset,
    load_json,
    load_results,
    make_figures_from_config,
    make_notebook_inputs,
    run_double_gyre_composed_benchmark,
    run_double_gyre_composed_dt_sweep_benchmark,
    run_double_gyre_local_benchmark,
    run_double_gyre_seed_sweep_benchmark,
    run_lgr_experiment_from_config,
    run_nonlinear_order_benchmark,
    save_json,
)


def _linear3d_config() -> dict:
    return {
        "case": "linear3d",
        "dataset_id": "test_linear3d_random_tiny_seed0",
        "layout": "random",
        "particle_count": 30,
        "seed": 0,
        "tier": "tiny",
        "time_count": 5,
        "time_span": [0.0, 1.0],
    }


def _model_config() -> dict:
    return {
        "k_neighbors": 8,
        "metrics": ["ftle", "cauchy_green"],
        "name": "array_lgr_test",
        "regression": {"name": "pseudoinverse", "regularization": None},
    }


def test_generate_dataset_round_trips_npz_and_json(tmp_path: Path) -> None:
    artifact = generate_dataset_from_config(_linear3d_config(), tmp_path)
    loaded = load_dataset(artifact.npz_path)

    assert artifact.npz_path.exists()
    assert artifact.metadata_path.exists()
    assert loaded.dataset_id == "test_linear3d_random_tiny_seed0"
    assert loaded.arrays["positions"].shape == (30, 5, 3)
    assert loaded.arrays["observed_mask"].shape == (30, 5)
    assert loaded.metadata["case"] == "linear3d"


def test_gridded_dataset_uses_long_axis_count_and_full_domain(tmp_path: Path) -> None:
    artifact = generate_dataset_from_config(
        {
            "flow": "double_gyre",
            "mode": "gridded",
            "n_particles": 6,
            "time_count": 2,
            "time_span": [0.0, 0.1],
            "integrator": {"n_jobs": 1},
        },
        tmp_path,
    )
    initial = artifact.arrays["initial_conditions"]

    assert initial.shape == (18, 2)
    assert len(np.unique(initial[:, 0])) == 6
    assert len(np.unique(initial[:, 1])) == 3
    assert np.allclose(initial.min(axis=0), [0.0, 0.0])
    assert np.allclose(initial.max(axis=0), [2.0, 1.0])
    assert artifact.metadata["requested_particle_count_semantics"] == "tracers_along_long_axis"


def test_dataset_time_step_controls_saved_times(tmp_path: Path) -> None:
    artifact = generate_dataset_from_config(
        {
            "case": "linear3d",
            "layout": "random",
            "particle_count": 5,
            "seed": 0,
            "time_span": [0.0, 1.0],
            "time_step": 0.25,
        },
        tmp_path,
    )

    np.testing.assert_allclose(artifact.arrays["times"], [0.0, 0.25, 0.5, 0.75, 1.0])
    assert artifact.metadata["time_step"] == 0.25


def test_polynomial_map_dataset_supports_quartic_terms(tmp_path: Path) -> None:
    artifact = generate_dataset_from_config(
        {
            "flow": "polynomial_map",
            "dim": 2,
            "layout": "random",
            "particle_count": 20,
            "seed": 0,
            "time_count": 2,
            "polynomial_order": 4,
            "map": {"higher_order_scale": 0.04},
        },
        tmp_path,
    )

    terms = artifact.arrays["reference_terms"]
    coefficients = artifact.arrays["reference_coefficients"]

    assert artifact.metadata["case"] == "polynomial_map"
    assert artifact.metadata["category"] == "synthetic2d"
    assert artifact.metadata["polynomial_order"] == 4
    assert artifact.arrays["positions"].shape == (20, 2, 2)
    assert terms.shape == (comb(2 + 4, 4), 2)
    assert coefficients.shape == (2, comb(2 + 4, 4))
    assert np.any(np.sum(terms, axis=1) == 4)
    assert np.any(np.abs(coefficients[:, np.sum(terms, axis=1) == 4]) > 0.0)


def test_ocean_gridded_synthetic_dataset_generation(tmp_path: Path) -> None:
    artifact = generate_dataset_from_config(
        {
            "flow": "ocean_gridded",
            "mode": "uniform_random",
            "n_particles": 12,
            "seed": 0,
            "source": {
                "kind": "synthetic",
                "lat_count": 8,
                "lat_range": [25.0, 27.0],
                "lon_count": 8,
                "lon_range": [-75.0, -72.0],
                "time_count": 5,
                "time_span": [0.0, 2.0],
            },
            "time_step": 0.5,
            "time_span": [0.0, 2.0],
            "integrator": {"max_step": 0.25, "n_jobs": 1},
        },
        tmp_path,
    )

    assert artifact.arrays["positions"].shape == (12, 5, 2)
    assert artifact.metadata["category"] == "ocean2d"
    assert artifact.metadata["domain"] == [[-75.0, -72.0], [25.0, 27.0]]
    assert artifact.metadata["periodic"] == [False, False]
    assert np.all(np.isfinite(artifact.arrays["positions"]))


def test_synthetic_lpt_dataset_and_model_configs(tmp_path: Path) -> None:
    dataset = generate_dataset_from_config(
        {
            "flow": "synthetic_lpt",
            "base_flow": "double_gyre",
            "layout": "random",
            "particle_count": 18,
            "seed": 11,
            "time_count": 3,
            "time_span": [0.0, 0.2],
            "integrator": {"max_step": 0.05, "n_jobs": 1},
            "lpt": {
                "detection_dropout_probability": 0.1,
                "fragmentation_probability": 0.05,
                "include_velocity": True,
                "nonuniform_seeding": True,
                "position_jitter_std": 1.0e-4,
            },
        },
        tmp_path / "datasets",
    )

    assert dataset.metadata["category"] == "synthetic_lpt"
    assert dataset.metadata["lpt"]["synthetic"] is True
    assert dataset.arrays["positions"].shape == (18, 3, 2)
    assert dataset.arrays["observed_mask"].shape == (18, 3)
    assert dataset.arrays["true_positions"].shape == (18, 3, 2)
    assert dataset.arrays["velocity"].shape == (18, 3, 2)
    assert dataset.arrays["quality_flag"].shape == (18, 3)
    assert np.mean(dataset.arrays["observed_mask"]) < 1.0

    model_configs = [
        {"name": "lpt_first_order", "regression": {"name": "pseudoinverse"}},
        {
            "name": "lpt_polynomial_order2",
            "regression": {"name": "polynomial_library", "order": 2},
        },
        {
            "name": "lpt_anchored_gp",
            "regression": {
                "name": "anchored_gp",
                "kernel_length_scale": 2.0,
                "regularization": 1e-8,
            },
        },
        {
            "name": "lpt_bootstrap",
            "regression": {
                "name": "bootstrap",
                "n_samples": 12,
                "sample_size": 0.75,
                "seed": 4,
                "min_valid_samples": 3,
            },
        },
        {
            "name": "lpt_model_selection",
            "regression": {
                "name": "model_selection",
                "candidate_models": ["first_order", "polynomial_order_2"],
                "random_state": 4,
            },
        },
    ]
    for cfg in model_configs:
        result = run_lgr_experiment_from_config(
            {"k_neighbors": 10, "metrics": ["ftle"], **cfg},
            dataset.npz_path,
            tmp_path / "results",
        )
        loaded = load_results(result.metadata_path)
        assert loaded.arrays["F"].shape == (18, 2, 2, 2)
        assert loaded.arrays["rms_residual"].shape == (18, 2)

    figure_summary = make_figures_from_config(
        {"outputs": ["lpt_coverage", "trajectory_layout", "residual_map"]},
        result.npz_path,
        tmp_path / "figures",
    )
    assert any("lpt_coverage" in Path(path).name for path in figure_summary["figures"])


def test_lpt_long_format_import_round_trips_npz_and_json(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {
            "particle_id": [2, 2, 3, 3],
            "time": [0.0, 1.0, 0.0, 1.0],
            "x": [0.0, 0.1, 1.0, 1.1],
            "y": [0.0, 0.0, 1.0, 1.2],
            "u": [0.1, 0.1, 0.1, 0.1],
            "v": [0.0, 0.0, 0.2, 0.2],
            "observed_mask": [True, True, True, False],
            "quality_flag": ["ok", "ok", "ok", "dropout"],
        }
    )
    source = tmp_path / "lpt.csv"
    table.to_csv(source, index=False)

    artifact = generate_dataset_from_config(
        {
            "case": "lpt_import",
            "dataset_id": "test_lpt_import",
            "source": str(source),
        },
        tmp_path / "datasets",
    )

    assert artifact.metadata["case"] == "lpt_import"
    assert artifact.metadata["category"] == "lpt"
    assert artifact.arrays["positions"].shape == (2, 2, 2)
    assert artifact.arrays["velocity"].shape == (2, 2, 2)
    assert artifact.arrays["observed_mask"].tolist() == [[True, True], [True, False]]
    assert artifact.arrays["quality_flag"][1, 1] == "dropout"


def test_periodic_dataset_generation_wraps_positions(tmp_path: Path) -> None:
    artifact = generate_dataset_from_config(
        {
            "flow": "abc_flow",
            "mode": "uniform_random",
            "n_particles": 8,
            "seed": 0,
            "time_span": [0.0, 0.2],
            "time_step": 0.1,
            "integrator": {"n_jobs": 1},
        },
        tmp_path,
    )
    positions = artifact.arrays["positions"]
    upper = 2.0 * np.pi

    assert np.nanmin(positions) >= 0.0
    assert np.nanmax(positions) <= upper


def test_run_lgr_experiment_writes_results_and_summary(tmp_path: Path) -> None:
    dataset = generate_dataset_from_config(_linear3d_config(), tmp_path / "datasets")

    result = run_lgr_experiment_from_config(
        _model_config(),
        dataset.npz_path,
        tmp_path / "results",
    )
    loaded = load_results(result.metadata_path)

    assert loaded.npz_path.exists()
    assert loaded.metadata["dataset_id"] == dataset.dataset_id
    assert loaded.arrays["F"].shape == (30, 4, 3, 3)
    assert loaded.arrays["ftle"].shape == (30, 4)
    assert loaded.metadata["coverage"]["deformation_valid_fraction"] > 0.9
    assert np.nanmean(loaded.arrays["rms_residual"]) < 1e-10


def test_run_lgr_experiment_writes_polynomial_library_arrays(tmp_path: Path) -> None:
    dataset = generate_dataset_from_config(_linear3d_config(), tmp_path / "datasets")
    model_config = {
        "k_neighbors": 12,
        "metrics": ["ftle", "cauchy_green"],
        "name": "array_lgr_polynomial_library_test",
        "regression": {
            "include_intercept": False,
            "length_scale": "rms",
            "name": "polynomial_library",
            "order": 2,
            "regularization": 0.0,
        },
    }

    result = run_lgr_experiment_from_config(
        model_config,
        dataset.npz_path,
        tmp_path / "results",
    )
    loaded = load_results(result.metadata_path)

    assert loaded.arrays["F"].shape == (30, 4, 3, 3)
    assert loaded.arrays["coefficients"].shape == (30, 4, 3, 9)
    assert loaded.arrays["hessian"].shape == (30, 4, 3, 3, 3)
    assert loaded.arrays["condition_number"].shape == (30, 4)
    assert loaded.arrays["length_scale"].shape == (30, 4)
    assert loaded.metadata["library_regression"]["term_count"] == 9
    assert loaded.metadata["coverage"]["deformation_valid_fraction"] > 0.9
    assert np.nanmean(loaded.arrays["rms_residual"]) < 1e-10


def test_polynomial_library_order_sweep_resolves_quartic_fixture(tmp_path: Path) -> None:
    dataset = generate_dataset_from_config(
        {
            "flow": "polynomial_map",
            "dim": 2,
            "layout": "random",
            "particle_count": 90,
            "seed": 3,
            "time_count": 2,
            "polynomial_order": 4,
            "map": {"higher_order_scale": 0.04},
        },
        tmp_path / "datasets",
    )
    base_model = {
        "k_neighbors": 30,
        "metrics": ["ftle", "cauchy_green"],
        "regression": {
            "include_intercept": False,
            "length_scale": "rms",
            "name": "polynomial_library",
            "regularization": 0.0,
        },
    }

    order1_cfg = {
        **base_model,
        "name": "array_lgr_polynomial_order1_test",
        "regression": {**base_model["regression"], "order": 1},
    }
    order4_cfg = {
        **base_model,
        "name": "array_lgr_polynomial_order4_test",
        "regression": {**base_model["regression"], "order": 4},
    }
    order1 = load_results(
        run_lgr_experiment_from_config(
            order1_cfg,
            dataset.npz_path,
            tmp_path / "results",
        ).metadata_path
    )
    order4 = load_results(
        run_lgr_experiment_from_config(
            order4_cfg,
            dataset.npz_path,
            tmp_path / "results",
        ).metadata_path
    )

    assert order4.arrays["coefficients"].shape == (90, 1, 2, 14)
    assert order4.metadata["library_regression"]["term_count"] == 14
    assert order4.metadata["coverage"]["deformation_valid_fraction"] > 0.9
    assert np.nanmean(order4.arrays["rms_residual"]) < 1e-10
    assert np.nanmean(order1.arrays["rms_residual"]) > 1e3 * np.nanmean(
        order4.arrays["rms_residual"]
    )

    figure_summary = make_figures_from_config(
        {"outputs": ["condition_number", "normalized_residual", "length_scale"]},
        order4.npz_path,
        tmp_path / "figures",
    )
    figure_paths = [Path(path) for path in figure_summary["figures"]]
    assert any("condition_number" in path.name for path in figure_paths)
    assert any("normalized_residual" in path.name for path in figure_paths)
    assert any("length_scale" in path.name for path in figure_paths)


def test_anchored_gp_experiment_writes_kernel_diagnostics(tmp_path: Path) -> None:
    dataset = generate_dataset_from_config(
        {
            "flow": "polynomial_map",
            "dim": 2,
            "layout": "random",
            "particle_count": 50,
            "seed": 4,
            "time_count": 2,
            "polynomial_order": 3,
            "map": {"higher_order_scale": 0.03},
        },
        tmp_path / "datasets",
    )
    model_config = {
        "k_neighbors": 20,
        "metrics": ["ftle", "cauchy_green"],
        "name": "array_lgr_anchored_gp_test",
        "regression": {
            "compute_hessian": True,
            "kernel": "rbf",
            "kernel_length_scale": 2.0,
            "length_scale_mode": "rms",
            "name": "anchored_gp",
            "regularization": 1e-8,
            "signal_variance": 1.0,
        },
    }

    result = run_lgr_experiment_from_config(
        model_config,
        dataset.npz_path,
        tmp_path / "results",
    )
    loaded = load_results(result.metadata_path)

    assert loaded.arrays["F"].shape == (50, 1, 2, 2)
    assert loaded.arrays["coefficients"].shape == (50, 1, 2, 20)
    assert loaded.arrays["hessian"].shape == (50, 1, 2, 2, 2)
    assert loaded.arrays["condition_number"].shape == (50, 1)
    assert loaded.arrays["length_scale"].shape == (50, 1)
    assert loaded.arrays["prediction_variance"].shape == (50, 1, 20)
    assert loaded.arrays["prediction_uncertainty"].shape == (50, 1)
    assert loaded.arrays["F_variance"].shape == (50, 1, 2, 2)
    assert loaded.arrays["F_uncertainty"].shape == (50, 1)
    assert loaded.arrays["hessian_variance"].shape == (50, 1, 2, 2, 2)
    assert loaded.arrays["hessian_uncertainty"].shape == (50, 1)
    assert np.nanmin(loaded.arrays["prediction_variance"]) >= 0.0
    assert np.nanmin(loaded.arrays["F_variance"]) >= 0.0
    assert np.nanmin(loaded.arrays["hessian_variance"]) >= 0.0
    assert loaded.metadata["experimental_regression"]["name"] == "anchored_gp"
    assert loaded.metadata["experimental_regression"]["kernel"] == "rbf"
    assert (
        loaded.metadata["experimental_regression"]["uncertainty"]
        == "gp_latent_posterior_variance"
    )
    assert loaded.metadata["coverage"]["deformation_valid_fraction"] > 0.9
    assert np.nanmean(loaded.arrays["rms_residual"]) < 1e-4

    figure_summary = make_figures_from_config(
        {"outputs": ["prediction_uncertainty", "F_uncertainty", "hessian_uncertainty"]},
        loaded.npz_path,
        tmp_path / "figures",
    )
    figure_paths = [Path(path) for path in figure_summary["figures"]]
    assert any("prediction_uncertainty" in path.name for path in figure_paths)
    assert any("F_uncertainty" in path.name for path in figure_paths)
    assert any("hessian_uncertainty" in path.name for path in figure_paths)


def test_nonlinear_order_benchmark_demonstrates_higher_order_accuracy(
    tmp_path: Path,
) -> None:
    summary = run_nonlinear_order_benchmark(
        tmp_path / "nonlinear_benchmark",
        map_count=1,
        grid_size=9,
        circle_count=72,
        k_neighbors=28,
        seed=7,
        nonlinear_scale=0.14,
    )

    stats = summary["statistics"]
    assert summary["analysis"]["circle_sampling"] == (
        "isotropic normal distribution centered at the origin"
    )
    assert summary["analysis"]["circle_standard_deviation"] > 0.0
    assert Path(summary["summary_json"]).exists()
    assert Path(summary["stats_csv"]).exists()
    assert Path(summary["figures"]["grid"]).exists()
    assert Path(summary["figures"]["circle"]).exists()
    assert Path(summary["figures"]["residual_summary"]).exists()
    assert Path(summary["figures"]["gradient_error_summary"]).exists()

    def row(layout: str, estimator: str) -> dict:
        matches = [
            item for item in stats
            if item["layout"] == layout and item["estimator"] == estimator
        ]
        assert len(matches) == 1
        return matches[0]

    for layout in ("grid", "circle"):
        linear_rmse = row(layout, "regular_lgr")["prediction_rmse"]
        fifth_rmse = row(layout, "polynomial_order_5")["prediction_rmse"]
        fifth_F_error = row(layout, "polynomial_order_5")["F_error_fro"]
        gp_rmse = row(layout, "anchored_gp")["prediction_rmse"]
        optimized_gp_rmse = row(layout, "optimized_gp")["prediction_rmse"]
        baseline_row = row(layout, "regular_lgr")

        assert np.isfinite(linear_rmse)
        assert np.isfinite(fifth_rmse)
        assert np.isfinite(fifth_F_error)
        assert np.isfinite(gp_rmse)
        assert np.isfinite(optimized_gp_rmse)
        assert baseline_row["attempted_analysis_particle_count"] == 1
        assert baseline_row["training_neighbor_count"] == baseline_row["particle_count"] - 1
        assert baseline_row["target_particle_count"] == baseline_row["particle_count"] - 1
        assert fifth_rmse < 1e-8
        assert fifth_F_error < 1e-8
        assert fifth_rmse < 1e-5 * linear_rmse
        assert optimized_gp_rmse < 1e-5 * linear_rmse
        assert optimized_gp_rmse < gp_rmse
        assert row(layout, "optimized_gp")["optimized_kernel_type"] in {
            "rbf",
            "matern32",
            "matern52",
            "rational_quadratic",
            "polynomial",
        }
        assert row(layout, "anchored_gp")["prediction_uncertainty_mean"] >= 0.0


def test_nonlinear_order_benchmark_allows_deformation_order_above_regression_order(
    tmp_path: Path,
) -> None:
    summary = run_nonlinear_order_benchmark(
        tmp_path / "sixth_order_benchmark",
        map_order=6,
        max_regression_order=5,
        optimized_gp_max_degree=6,
        map_count=1,
        grid_size=7,
        circle_count=36,
        seed=13,
        deformation_preset="dramatic",
        nonlinear_scale=0.2,
    )

    estimator_keys = {item["key"] for item in summary["estimators"]}
    stats_keys = {item["estimator"] for item in summary["statistics"]}

    assert summary["map_order"] == 6
    assert summary["max_regression_order"] == 5
    assert summary["optimized_gp_max_degree"] == 6
    assert summary["config"]["deformation_preset"] == "dramatic"
    assert "polynomial_order_5" in estimator_keys
    assert "polynomial_order_6" not in estimator_keys
    assert estimator_keys == stats_keys
    assert Path(summary["figures"]["grid"]).exists()
    assert Path(summary["figures"]["circle"]).exists()
    assert Path(summary["figures"]["gradient_error_summary"]).exists()

    optimized_rows = [
        row for row in summary["statistics"]
        if row["estimator"] == "optimized_gp"
    ]
    assert optimized_rows
    assert all(row["optimized_kernel_type"] in {
        "rbf",
        "matern32",
        "matern52",
        "rational_quadratic",
        "polynomial",
    } for row in optimized_rows)
    assert all(np.isfinite(row["F_error_fro"]) for row in summary["statistics"])


def test_nonlinear_order_benchmark_supports_mixed_analytic_samples(
    tmp_path: Path,
) -> None:
    summary = run_nonlinear_order_benchmark(
        tmp_path / "mixed_analytic_benchmark",
        deformation_family="mixed_analytic",
        deformation_preset="dramatic",
        max_regression_order=3,
        optimized_gp_max_degree=4,
        map_count=2,
        sample_map_count=2,
        grid_size=7,
        circle_count=36,
        seed=19,
        nonlinear_scale=0.2,
    )

    assert summary["config"]["deformation_family"] == "mixed_analytic"
    assert summary["sample_map_count"] == 2
    assert summary["figures"]["grid"] == summary["figures"]["grid_map00"]
    assert Path(summary["figures"]["grid_map01"]).exists()
    assert Path(summary["figures"]["circle_map01"]).exists()
    assert Path(summary["figures"]["gradient_error_summary"]).exists()
    assert {row["deformation_family"] for row in summary["statistics"]} == {
        "mixed_analytic"
    }
    assert "polynomial_order_4" not in {
        item["key"] for item in summary["estimators"]
    }
    for layout in ("grid", "circle"):
        layout_rows = [
            row for row in summary["statistics"]
            if row["layout"] == layout
        ]
        assert all(np.isfinite(row["F_error_fro"]) for row in layout_rows)
        linear_error = [
            row["F_error_fro"] for row in layout_rows
            if row["estimator"] == "regular_lgr"
        ][0]
        best_error = min(row["F_error_fro"] for row in layout_rows)
        assert best_error < linear_error


def test_double_gyre_local_benchmark_saves_gradient_ftle_and_noise_artifacts(
    tmp_path: Path,
) -> None:
    summary = run_double_gyre_local_benchmark(
        tmp_path / "double_gyre_local_benchmark",
        center=(1.0, 0.5),
        particle_count=24,
        neighborhood_radius=0.08,
        T=0.3,
        max_regression_order=4,
        optimized_gp_max_degree=4,
        seed=5,
        noise_std=1.0e-4,
        noise_mode="final",
        max_step=0.05,
        n_jobs=1,
    )

    assert Path(summary["summary_json"]).exists()
    assert Path(summary["stats_csv"]).exists()
    assert Path(summary["figures"]["predictions"]).exists()
    assert Path(summary["figures"]["gradient_error_summary"]).exists()
    assert Path(summary["figures"]["ftle_error_summary"]).exists()
    assert Path(summary["figures"]["timing_summary"]).exists()
    assert summary["analysis"]["particle_count_includes_center"] is True
    assert summary["baseline"]["method"] == "finite_difference"
    assert summary["baseline"]["point_count"] == 5
    assert summary["baseline"]["step_effective"] == 0.005
    assert np.asarray(summary["baseline"]["F"]).shape == (2, 2)
    assert np.isfinite(summary["baseline"]["ftle"])

    stats_keys = {row["estimator"] for row in summary["statistics"]}
    assert stats_keys == {
        "regular_lgr",
        "polynomial_order_2",
        "polynomial_order_3",
        "polynomial_order_4",
        "anchored_gp",
        "optimized_gp",
    }
    assert all(np.isfinite(row["F_error_fro"]) for row in summary["statistics"])
    assert all(np.isfinite(row["ftle_error_abs"]) for row in summary["statistics"])
    assert all(row["fit_seconds"] >= 0.0 for row in summary["statistics"])

    with np.load(summary["data"]["npz"]) as data:
        assert data["baseline_F"].shape == (2, 2)
        assert data["baseline_positions"].shape[0] == 5
        assert data["predictions"].shape[0] == len(summary["estimators"])
        observed = data["observed_positions"]
        domain = data["domain"]
        assert np.nanmin(observed[..., 0]) >= domain[0, 0]
        assert np.nanmax(observed[..., 0]) <= domain[0, 1]
        assert np.nanmin(observed[..., 1]) >= domain[1, 0]
        assert np.nanmax(observed[..., 1]) <= domain[1, 1]
        assert np.any(np.abs(data["applied_noise"][:, -1, :]) > 0.0)


def test_double_gyre_seed_sweep_aggregates_stats_and_one_deformation_plot(
    tmp_path: Path,
) -> None:
    summary = run_double_gyre_seed_sweep_benchmark(
        tmp_path / "double_gyre_seed_sweep",
        seed_count=2,
        seed_start=3,
        sample_seed_index=1,
        center=(1.0, 0.5),
        particle_count=12,
        neighborhood_radius=0.08,
        T=0.2,
        baseline_radius=1.0e-4,
        max_regression_order=3,
        optimized_gp_max_degree=3,
        max_step=0.05,
        n_jobs=1,
    )

    assert Path(summary["summary_json"]).exists()
    assert Path(summary["stats_csv"]).exists()
    assert Path(summary["aggregate_stats_csv"]).exists()
    assert Path(summary["figures"]["sample_deformation"]).exists()
    assert Path(summary["figures"]["gradient_error_summary"]).exists()
    assert Path(summary["figures"]["ftle_error_summary"]).exists()
    assert summary["seed_count"] == 2
    assert summary["sample_seed"] == 4
    assert len(summary["statistics"]) == 2 * len(summary["estimators"])

    expected_estimators = {
        "regular_lgr",
        "polynomial_order_2",
        "polynomial_order_3",
        "anchored_gp",
        "optimized_gp",
    }
    assert set(summary["aggregate_statistics"]) == expected_estimators
    for estimator in expected_estimators:
        metrics = summary["aggregate_statistics"][estimator]["metrics"]
        assert metrics["F_error_fro"]["count"] == 2
        assert metrics["ftle_error_abs"]["count"] == 2
        assert metrics["fit_seconds"]["mean"] >= 0.0


def test_double_gyre_composed_benchmark_compares_chain_and_edmd(
    tmp_path: Path,
) -> None:
    summary = run_double_gyre_composed_benchmark(
        tmp_path / "double_gyre_composed",
        center=(1.0, 0.5),
        particle_count=10,
        neighborhood_radius=0.06,
        T=0.4,
        dt=0.2,
        baseline_radius=1.0e-5,
        polynomial_orders=(2,),
        edmd_orders=(2,),
        max_step=0.05,
        n_jobs=1,
    )

    assert Path(summary["summary_json"]).exists()
    assert Path(summary["final_stats_csv"]).exists()
    assert Path(summary["step_stats_csv"]).exists()
    assert Path(summary["figures"]["F_error_summary"]).exists()
    assert Path(summary["figures"]["H_comparison_summary"]).exists()
    assert summary["step_count"] == 2
    assert np.asarray(summary["baseline"]["F"]).shape == (2, 2)
    assert np.isfinite(summary["baseline"]["finite_difference_vs_variational_F_error"])

    methods = {row["method"] for row in summary["methods"]}
    assert methods == {
        "polynomial_order_2_chain",
        "rbf_gp_chain",
        "edmd_order_2_chain",
        "edmd_order_2_K",
    }
    for row in summary["methods"]:
        assert np.isfinite(row["F_error_fro"])
        assert np.isfinite(row["ftle_error_abs"])
        assert np.isfinite(row["integrated_normalized_residual"])

        # The composed benchmark must publish the same dimensionless,
        # duration-weighted metric as compose_deformation: E-tilde(T), not an
        # arithmetic mean of dimensional endpoint residuals. EDMD's two
        # composition variants share the same per-step local fits.
        step_method = (
            row["method"].rsplit("_", 1)[0]
            if row["method"].startswith("edmd_order_")
            else row["method"]
        )
        step_rows = pd.read_csv(summary["step_stats_csv"])
        step_rows = step_rows.loc[step_rows["method"] == step_method]
        normalized = step_rows["normalized_residual"].to_numpy(dtype=float)
        durations = (
            step_rows["t1"].to_numpy(dtype=float)
            - step_rows["t0"].to_numpy(dtype=float)
        )
        usable = np.isfinite(normalized) & np.isfinite(durations) & (durations > 0.0)
        expected = np.sqrt(np.sum(durations[usable] * normalized[usable] ** 2)
                           / np.sum(durations[usable]))
        np.testing.assert_allclose(
            row["integrated_normalized_residual"], expected,
            rtol=1e-12, atol=1e-15,
        )
    edmd_k = [
        row for row in summary["methods"]
        if row["method"] == "edmd_order_2_K"
    ][0]
    assert np.isfinite(edmd_k["F_chain_vs_K_error_fro"])
    assert np.isfinite(edmd_k["H_chain_vs_K_error_fro"])


def test_double_gyre_composed_benchmark_supports_chain_only_lgr(
    tmp_path: Path,
) -> None:
    summary = run_double_gyre_composed_benchmark(
        tmp_path / "double_gyre_composed_chain_only",
        center=(1.0, 0.5),
        particle_count=10,
        neighborhood_radius=0.06,
        T=0.4,
        dt=0.2,
        baseline_radius=1.0e-5,
        include_standard_lgr=True,
        polynomial_orders=(2,),
        edmd_orders=(),
        max_step=0.05,
        n_jobs=1,
    )

    assert Path(summary["summary_json"]).exists()
    assert Path(summary["figures"]["F_error_summary"]).exists()
    assert "H_comparison_summary" not in summary["figures"]
    assert summary["config"]["include_standard_lgr"] is True
    assert summary["config"]["edmd_orders"] == []

    methods = {row["method"] for row in summary["methods"]}
    assert methods == {
        "regular_lgr_chain",
        "polynomial_order_2_chain",
        "rbf_gp_chain",
    }
    assert {row["kind"] for row in summary["methods"]} == {
        "lgr_chain",
        "coordinate_chain",
    }
    for row in summary["methods"]:
        assert np.isfinite(row["F_error_fro"])
        assert np.isfinite(row["ftle_error_abs"])


def test_double_gyre_composed_dt_sweep_aggregates_centers_and_dts(
    tmp_path: Path,
) -> None:
    summary = run_double_gyre_composed_dt_sweep_benchmark(
        tmp_path / "double_gyre_composed_dt_sweep",
        dt_values=(0.2, 0.4),
        center_count=2,
        center_seed=11,
        particle_count=10,
        neighborhood_radius=0.06,
        T=0.4,
        baseline_radius=1.0e-5,
        polynomial_orders=(2,),
        max_step=0.05,
        n_jobs=1,
    )

    assert Path(summary["summary_json"]).exists()
    assert Path(summary["stats_csv"]).exists()
    assert Path(summary["aggregate_stats_csv"]).exists()
    assert Path(summary["centers_csv"]).exists()
    assert Path(summary["figures"]["F_error_by_dt"]).exists()
    assert Path(summary["figures"]["ftle_error_by_dt"]).exists()
    assert summary["center_count"] == 2
    assert summary["dt_values"] == [0.2, 0.4]
    assert len(summary["runs"]) == 4
    assert len(summary["statistics"]) == 2 * 2 * len(summary["estimators"])

    methods = {item["key"] for item in summary["estimators"]}
    assert methods == {
        "regular_lgr_chain",
        "polynomial_order_2_chain",
        "rbf_gp_chain",
    }
    for dt_key, by_method in summary["aggregate_statistics"].items():
        assert dt_key in {"0.2", "0.4"}
        assert set(by_method) == methods
        for metrics in by_method.values():
            assert metrics["metrics"]["F_error_fro"]["count"] == 2
            assert metrics["metrics"]["ftle_error_abs"]["count"] == 2
            assert metrics["metrics"]["integrated_normalized_residual"]["count"] == 2


def test_lgr_step_time_controls_deformation_intervals(tmp_path: Path) -> None:
    dataset = generate_dataset_from_config(
        {
            "case": "linear3d",
            "layout": "random",
            "particle_count": 30,
            "seed": 0,
            "time_span": [0.0, 1.0],
            "time_step": 0.25,
        },
        tmp_path / "datasets",
    )
    result = run_lgr_experiment_from_config(
        {
            "k_neighbors": 8,
            "metrics": ["ftle"],
            "name": "array_lgr_step_test",
            "regression": {"name": "pseudoinverse", "regularization": None},
            "step_time": 0.5,
        },
        dataset.npz_path,
        tmp_path / "results",
    )
    loaded = load_results(result.npz_path)

    assert loaded.arrays["F"].shape == (30, 3, 3, 3)
    assert loaded.metadata["lgr_step"]["step_stride"] == 2
    assert loaded.metadata["lgr_step"]["step_time"] == 0.5


def test_make_figures_and_notebook_inputs(tmp_path: Path) -> None:
    dataset = generate_dataset_from_config(_linear3d_config(), tmp_path / "datasets")
    result = run_lgr_experiment_from_config(
        _model_config(),
        dataset.npz_path,
        tmp_path / "results",
    )

    figure_summary = make_figures_from_config(
        {"name": "test_report"},
        result.npz_path,
        tmp_path / "figures",
    )
    notebook_summary = make_notebook_inputs(result.npz_path, tmp_path / "notebooks")

    figure_paths = [Path(path) for path in figure_summary["figures"]]
    assert figure_paths
    assert all(path.exists() for path in figure_paths)
    assert any(path.suffix == ".png" for path in figure_paths)
    assert any(path.suffix == ".pdf" for path in figure_paths)
    assert (tmp_path / "figures" / "figure_summary.json").exists()
    assert notebook_summary.exists()
    assert load_json(notebook_summary)["arrays"]["F"]["shape"] == [30, 4, 3, 3]


def test_cli_entrypoints_run_tiny_workflow(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    dataset_config = save_json(config_dir / "dataset.json", _linear3d_config())
    model_config = save_json(config_dir / "model.json", _model_config())
    figure_config = save_json(config_dir / "figures.json", {"name": "test_report"})
    env = dict(os.environ)
    env["PYTHONPATH"] = "src"

    dataset_proc = subprocess.run(
        [
            sys.executable,
            "scripts/experiments/generate_dataset.py",
            "--config",
            str(dataset_config),
            "--output-dir",
            str(tmp_path / "datasets"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    dataset_path = dataset_proc.stdout.strip()

    result_proc = subprocess.run(
        [
            sys.executable,
            "scripts/experiments/run_lgr_experiment.py",
            "--config",
            str(model_config),
            "--dataset",
            dataset_path,
            "--output-dir",
            str(tmp_path / "results"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    result_path = result_proc.stdout.strip()

    subprocess.run(
        [
            sys.executable,
            "scripts/experiments/make_figures.py",
            "--config",
            str(figure_config),
            "--results",
            result_path,
            "--output-dir",
            str(tmp_path / "figures"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )

    subprocess.run(
        [
            sys.executable,
            "scripts/experiments/make_notebook_inputs.py",
            "--results",
            result_path,
            "--output-dir",
            str(tmp_path / "notebooks"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )

    assert Path(dataset_path).exists()
    assert Path(result_path).exists()
    assert (tmp_path / "figures" / "figure_summary.json").exists()
    assert (tmp_path / "notebooks" / "notebook_inputs.json").exists()


def test_hpc_launcher_templates_reference_experiment_entrypoints() -> None:
    root = Path(__file__).resolve().parents[1]
    for launcher in [
        root / "configs/experiments/launchers/run_lgr_experiment.sbatch",
        root / "configs/experiments/launchers/run_lgr_experiment.flux",
    ]:
        text = launcher.read_text(encoding="utf-8")
        assert "scripts/experiments/generate_dataset.py" in text
        assert "scripts/experiments/run_lgr_experiment.py" in text
        assert "scripts/experiments/make_figures.py" in text
        assert "scripts/experiments/make_notebook_inputs.py" in text


def test_gpu_flux_launchers_request_gpu_resources() -> None:
    root = Path(__file__).resolve().parents[1]
    for launcher in [
        root / "configs/experiments/launchers/generate_dense_dataset_gpu.flux",
        root / "configs/experiments/launchers/run_lgr_experiment_gpu.flux",
    ]:
        text = launcher.read_text(encoding="utf-8")
        assert "# flux:" in text
        assert "--gpus-per-slot=1" in text
        assert "python3 scripts/experiments/" in text


def test_production_dataset_configs_and_submission_helper_are_present() -> None:
    root = Path(__file__).resolve().parents[1]
    production_configs = sorted(
        (root / "configs/experiments/datasets/production_hpc").glob("*.json")
    )
    assert len(production_configs) == 4
    for config in production_configs:
        data = load_json(config)
        assert data["category"] == "production_hpc"
        assert data["mode"] == "uniform_random"
        assert data["time_span"][-1] == 100.0

    helper = root / "scripts/experiments/submit_production_datasets.sh"
    text = helper.read_text(encoding="utf-8")
    assert "submit_flux" in text
    assert "submit_slurm" in text
    for config in production_configs:
        # The shell helper always spells paths with forward slashes, so compare
        # against the POSIX form rather than the platform-native separator.
        assert config.relative_to(root).as_posix() in text


def test_gpu_extras_include_cuda_and_rocm_targets() -> None:
    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]

    assert "cuda" in extras
    assert "rocm" in extras
    assert any("cuda" in dep for dep in extras["cuda"])
    assert any("rocm" in dep for dep in extras["rocm"])
