"""Local Double Gyre regression benchmark for Paper 1 experiments."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp

from lgr.experiments.artifacts import save_json
from lgr.experiments.nonlinear_benchmark import (
    _DIM,
    _MapFixture,
    _estimator_colors,
    _estimator_specs,
    _fit_all_estimators,
    _ftle_from_F,
    _ordinal_label,
    _plot_prediction_grid,
    _statistics_row,
    _write_stats_csv,
)
from lgr.experimental.regression import (
    AnchoredGPDeformationRegression,
    LibraryDeformationRegression,
    PolynomialBasis,
)
from lgr.flows.gyre import DOUBLE_GYRE_DOMAIN, DoubleGyre
from lgr.regression import PseudoinverseRegression

import matplotlib.pyplot as plt


_DOMAIN = np.asarray(DOUBLE_GYRE_DOMAIN["domain"], dtype=float)


def run_double_gyre_local_benchmark(
    output_dir: str | Path,
    *,
    center: Sequence[float] = (1.0, 0.5),
    particle_count: int = 120,
    neighborhood_radius: float = 0.15,
    T: float = 5.0,
    time_count: int = 2,
    baseline_method: str = "finite_difference",
    baseline_grid_size: int = 21,
    baseline_radius: float | None = None,
    max_regression_order: int = 4,
    optimized_gp_max_degree: int | None = None,
    seed: int = 23,
    flow_parameters: Mapping[str, float] | None = None,
    gp_kernel_length_scale: float = 2.0,
    gp_regularization: float = 1.0e-8,
    condition_threshold: float = 1.0e14,
    noise_std: float = 0.0,
    noise_mode: str = "final",
    noise_seed: int | None = None,
    method: str = "RK45",
    rtol: float = 1.0e-9,
    atol: float = 1.0e-11,
    max_step: float | None = 0.02,
    n_jobs: int = 1,
    save_prediction_plot: bool = True,
    save_metric_plots: bool = True,
) -> dict[str, Any]:
    """Run a local Double Gyre regression comparison and save artifacts.

    The benchmark samples one local cloud around ``center``, integrates it
    through the Double Gyre flow, fits each estimator once at the center using
    every displayed non-center tracer, and compares the central deformation
    gradient against a fine-grid affine baseline centered at the same location.
    """

    center_arr = _validate_center(center)
    if particle_count < 3:
        raise ValueError("particle_count must be at least 3")
    if neighborhood_radius <= 0.0:
        raise ValueError("neighborhood_radius must be positive")
    if T <= 0.0:
        raise ValueError("T must be positive")
    if time_count < 2:
        raise ValueError("time_count must be at least 2")
    if max_regression_order < 1:
        raise ValueError("max_regression_order must be at least 1")
    if optimized_gp_max_degree is None:
        optimized_gp_max_degree = max(6, max_regression_order)
    if optimized_gp_max_degree < 1:
        raise ValueError("optimized_gp_max_degree must be at least 1")
    if baseline_method not in {"finite_difference", "grid_affine"}:
        raise ValueError("baseline_method must be 'finite_difference' or 'grid_affine'")
    if baseline_method == "grid_affine" and (
        baseline_grid_size < 3 or baseline_grid_size % 2 == 0
    ):
        raise ValueError("baseline_grid_size must be an odd integer at least 3")
    if noise_std < 0.0:
        raise ValueError("noise_std must be nonnegative")

    basis_size = len(PolynomialBasis(order=max_regression_order, dim=_DIM).terms)
    if particle_count - 1 < basis_size:
        raise ValueError(
            "particle_count is too small for the requested polynomial order; "
            f"need at least {basis_size + 1} particles including the center"
        )

    output = Path(output_dir)
    figure_dir = output / "figures"
    data_dir = output / "data"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    flow = DoubleGyre(parameters=dict(flow_parameters or {}))
    times = np.linspace(0.0, float(T), int(time_count), dtype=float)
    rng = np.random.default_rng(seed)
    initial = _sample_local_cloud(
        center_arr,
        neighborhood_radius,
        particle_count,
        rng=rng,
        domain=_DOMAIN,
    )
    requested_baseline_radius = (
        0.005 if baseline_radius is None else float(baseline_radius)
    )
    if baseline_method == "finite_difference":
        baseline_initial, baseline_effective_radius = _finite_difference_stencil(
            center_arr,
            requested_baseline_radius,
            domain=_DOMAIN,
        )
    else:
        baseline_initial, baseline_effective_radius = _centered_grid(
            center_arr,
            requested_baseline_radius,
            baseline_grid_size,
            domain=_DOMAIN,
        )

    clean_positions = _integrate_flow(
        flow,
        initial,
        times,
        domain=_DOMAIN,
        method=method,
        n_jobs=n_jobs,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    baseline_positions = _integrate_flow(
        flow,
        baseline_initial,
        times,
        domain=_DOMAIN,
        method=method,
        n_jobs=n_jobs,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )

    noise_rng = np.random.default_rng(seed + 1009 if noise_seed is None else noise_seed)
    observed_positions, applied_noise = _apply_synthetic_noise(
        clean_positions,
        std=noise_std,
        mode=noise_mode,
        rng=noise_rng,
        domain=_DOMAIN,
    )

    baseline_final = baseline_positions[:, -1, :]
    baseline_F = _baseline_deformation_gradient(
        center_arr,
        baseline_initial,
        baseline_final,
        method=baseline_method,
    )
    baseline_ftle = _ftle_from_F(baseline_F, float(T))
    true_F = np.broadcast_to(
        baseline_F,
        (observed_positions.shape[0], _DIM, _DIM),
    ).copy()

    fixture = _MapFixture(
        layout="local_cloud",
        map_index=0,
        deformation_family="double_gyre",
        deformation_name="double_gyre",
        deformation_label=f"Double Gyre T={float(T):g}",
        deformation_metadata={
            "time_horizon": float(T),
            "flow_parameters": dict(flow.parameters),
            "baseline_method": baseline_method,
            "baseline_grid_size": (
                int(baseline_grid_size) if baseline_method == "grid_affine" else None
            ),
            "baseline_point_count": int(baseline_initial.shape[0]),
            "baseline_step_requested": float(requested_baseline_radius),
            "baseline_step_effective": float(baseline_effective_radius),
            "center": center_arr.tolist(),
        },
        map_order=0,
        initial=observed_positions[:, 0, :],
        final=observed_positions[:, -1, :],
        true_F=true_F,
        coefficients=np.empty((_DIM, 0), dtype=float),
        terms=tuple(),
        analysis_center_index=0,
    )

    estimators = _estimator_specs(max_regression_order)
    outputs = _fit_all_estimators(
        fixture,
        times,
        max_regression_order=max_regression_order,
        optimized_gp_max_degree=optimized_gp_max_degree,
        gp_kernel_length_scale=gp_kernel_length_scale,
        gp_regularization=gp_regularization,
        condition_threshold=condition_threshold,
    )
    stats = [_statistics_row(fixture, estimator) for estimator in outputs]

    data_path = data_dir / "double_gyre_local_cloud.npz"
    _save_data_artifact(
        data_path,
        clean_positions=clean_positions,
        observed_positions=observed_positions,
        applied_noise=applied_noise,
        baseline_positions=baseline_positions,
        baseline_F=baseline_F,
        baseline_ftle=baseline_ftle,
        times=times,
        center=center_arr,
        domain=_DOMAIN,
        outputs=outputs,
        flow_parameters=flow.parameters,
        config={
            "particle_count": int(particle_count),
            "neighborhood_radius": float(neighborhood_radius),
            "baseline_method": baseline_method,
            "baseline_grid_size": int(baseline_grid_size),
            "baseline_step_requested": float(requested_baseline_radius),
            "baseline_step_effective": float(baseline_effective_radius),
            "noise_std": float(noise_std),
            "noise_mode": noise_mode,
        },
    )

    stats_csv = output / "stats.csv"
    _write_stats_csv(stats_csv, stats)

    figures: dict[str, str] = {}
    if save_prediction_plot:
        prediction_figure = figure_dir / "double_gyre_predictions.png"
        _plot_prediction_grid(
            fixture,
            outputs,
            prediction_figure,
            title=f"Double Gyre local cloud at ({center_arr[0]:.3g}, {center_arr[1]:.3g})",
        )
        figures["predictions"] = str(prediction_figure)
    if save_metric_plots:
        residual_figure = figure_dir / "residual_summary.png"
        _plot_metric_summary(
            stats,
            residual_figure,
            estimators,
            metric_key="endpoint_fit_rmse",
            ylabel="Endpoint Fit RMSE",
            title="Single-center Double Gyre in-sample endpoint fit error",
        )
        gradient_figure = figure_dir / "gradient_error_summary.png"
        _plot_metric_summary(
            stats,
            gradient_figure,
            estimators,
            metric_key="F_error_fro",
            ylabel="F Frobenius Error",
            title="Central deformation-gradient error vs finite-difference baseline",
        )
        ftle_figure = figure_dir / "ftle_error_summary.png"
        _plot_metric_summary(
            stats,
            ftle_figure,
            estimators,
            metric_key="ftle_error_abs",
            ylabel="FTLE Absolute Error",
            title="Central FTLE error vs finite-difference baseline",
        )
        timing_figure = figure_dir / "timing_summary.png"
        _plot_metric_summary(
            stats,
            timing_figure,
            estimators,
            metric_key="fit_seconds",
            ylabel="Fit + Prediction Time (s)",
            title="Single-center regression operator timing",
        )
        figures.update({
            "residual_summary": str(residual_figure),
            "gradient_error_summary": str(gradient_figure),
            "ftle_error_summary": str(ftle_figure),
            "timing_summary": str(timing_figure),
        })

    summary = {
        "artifact_type": "double_gyre_local_benchmark",
        "flow": "double_gyre",
        "center": center_arr.tolist(),
        "time_horizon": float(T),
        "max_regression_order": int(max_regression_order),
        "optimized_gp_max_degree": int(optimized_gp_max_degree),
        "estimators": [
            {"key": key, "label": label} for key, label in estimators
        ],
        "baseline": {
            "method": baseline_method,
            "grid_size": (
                int(baseline_grid_size) if baseline_method == "grid_affine" else None
            ),
            "point_count": int(baseline_initial.shape[0]),
            "step_requested": float(requested_baseline_radius),
            "step_effective": float(baseline_effective_radius),
            "radius_requested": float(requested_baseline_radius),
            "radius_effective": float(baseline_effective_radius),
            "F": baseline_F.tolist(),
            "ftle": float(baseline_ftle),
        },
        "analysis": {
            "analysis_particle_rule": (
                "the exact requested center is inserted as particle 0 and is "
                "the only analysis center"
            ),
            "training_particle_rule": "all displayed non-center particles train the central local model",
            "prediction_error_rule": (
                "the reported endpoint residual is an in-sample fit residual over "
                "the same non-center particles used to train the single central "
                "local model; no predictions are averaged across analysis particles"
            ),
            "cloud_sampling": "uniform random samples in the disk-domain intersection around the requested center",
            "particle_count_includes_center": True,
        },
        "noise": {
            "std": float(noise_std),
            "mode": noise_mode,
            "seed": int(seed + 1009 if noise_seed is None else noise_seed),
            "domain_clipping": True,
            "note": (
                "regression and prediction residuals use observed endpoints; "
                "clean trajectories and applied noise are saved in the NPZ"
            ),
        },
        "config": {
            "center": center_arr.tolist(),
            "particle_count": int(particle_count),
            "neighborhood_radius": float(neighborhood_radius),
            "T": float(T),
            "time_count": int(time_count),
            "baseline_method": baseline_method,
            "baseline_grid_size": int(baseline_grid_size),
            "baseline_radius": (
                None if baseline_radius is None else float(baseline_radius)
            ),
            "seed": int(seed),
            "flow_parameters": dict(flow.parameters),
            "gp_kernel_length_scale": float(gp_kernel_length_scale),
            "gp_regularization": float(gp_regularization),
            "condition_threshold": float(condition_threshold),
            "method": method,
            "rtol": float(rtol),
            "atol": float(atol),
            "max_step": None if max_step is None else float(max_step),
            "n_jobs": int(n_jobs),
        },
        "statistics": stats,
        "stats_csv": str(stats_csv),
        "data": {"npz": str(data_path)},
        "figures": figures,
    }
    summary_json = save_json(output / "summary.json", summary)
    summary["summary_json"] = str(summary_json)
    _write_summary_markdown(output / "summary.md", summary)
    return summary


def run_double_gyre_seed_sweep_benchmark(
    output_dir: str | Path,
    *,
    seed_count: int = 32,
    seed_start: int = 0,
    sample_seed_index: int = 0,
    center: Sequence[float] = (1.0, 0.5),
    particle_count: int = 15,
    neighborhood_radius: float = 0.15,
    T: float = 15.0,
    time_count: int = 2,
    baseline_method: str = "finite_difference",
    baseline_grid_size: int = 21,
    baseline_radius: float | None = 1.0e-5,
    max_regression_order: int = 4,
    optimized_gp_max_degree: int | None = 6,
    flow_parameters: Mapping[str, float] | None = None,
    gp_kernel_length_scale: float = 2.0,
    gp_regularization: float = 1.0e-8,
    condition_threshold: float = 1.0e14,
    noise_std: float = 0.0,
    noise_mode: str = "final",
    noise_seed: int | None = None,
    method: str = "RK45",
    rtol: float = 1.0e-9,
    atol: float = 1.0e-11,
    max_step: float | None = 0.02,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Run a Double Gyre local benchmark over many random cloud seeds."""

    if seed_count < 1:
        raise ValueError("seed_count must be at least 1")
    if sample_seed_index < 0 or sample_seed_index >= seed_count:
        raise ValueError("sample_seed_index must select one of the generated seeds")

    output = Path(output_dir)
    runs_dir = output / "runs"
    figure_dir = output / "figures"
    output.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    all_stats: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []
    sample_deformation_figure: str | None = None
    sample_summary: Mapping[str, Any] | None = None

    for seed_index in range(seed_count):
        seed = seed_start + seed_index
        run_dir = runs_dir / f"seed_{seed:04d}"
        run_summary = run_double_gyre_local_benchmark(
            run_dir,
            center=center,
            particle_count=particle_count,
            neighborhood_radius=neighborhood_radius,
            T=T,
            time_count=time_count,
            baseline_method=baseline_method,
            baseline_grid_size=baseline_grid_size,
            baseline_radius=baseline_radius,
            max_regression_order=max_regression_order,
            optimized_gp_max_degree=optimized_gp_max_degree,
            seed=seed,
            flow_parameters=flow_parameters,
            gp_kernel_length_scale=gp_kernel_length_scale,
            gp_regularization=gp_regularization,
            condition_threshold=condition_threshold,
            noise_std=noise_std,
            noise_mode=noise_mode,
            noise_seed=None if noise_seed is None else noise_seed + seed_index,
            method=method,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            n_jobs=n_jobs,
            save_prediction_plot=seed_index == sample_seed_index,
            save_metric_plots=False,
        )
        if seed_index == sample_seed_index:
            sample_summary = run_summary
            sample_deformation_figure = run_summary["figures"].get("predictions")
        run_summaries.append({
            "seed": int(seed),
            "seed_index": int(seed_index),
            "summary_json": run_summary["summary_json"],
            "stats_csv": run_summary["stats_csv"],
            "data": run_summary["data"],
            "figures": run_summary["figures"],
        })
        for row in run_summary["statistics"]:
            row_with_seed = dict(row)
            row_with_seed["seed"] = int(seed)
            row_with_seed["seed_index"] = int(seed_index)
            all_stats.append(row_with_seed)

    estimators = [
        (str(item["key"]), str(item["label"]))
        for item in (sample_summary or run_summary)["estimators"]
    ]
    aggregate_metrics = (
        "endpoint_fit_rmse",
        "endpoint_fit_normalized_rmse",
        "prediction_rmse",
        "prediction_mae",
        "F_error_fro",
        "F_error_rmse",
        "F_relative_error",
        "F_det_error",
        "ftle_error_abs",
        "ftle_error_signed",
        "ftle_relative_error",
        "fit_seconds",
        "local_rms_mean",
        "prediction_valid_fraction",
    )
    aggregate_rows, aggregate_nested = _aggregate_seed_sweep_stats(
        all_stats,
        tuple(estimators),
        aggregate_metrics,
    )

    stats_csv = output / "stats.csv"
    aggregate_csv = output / "aggregate_stats.csv"
    _write_stats_csv(stats_csv, all_stats)
    _write_stats_csv(aggregate_csv, aggregate_rows)

    figures = {
        "sample_deformation": sample_deformation_figure,
    }
    aggregate_plot_specs = {
        "residual_summary": ("endpoint_fit_rmse", "Endpoint Fit RMSE"),
        "gradient_error_summary": ("F_error_fro", "F Frobenius Error"),
        "ftle_error_summary": ("ftle_error_abs", "FTLE Absolute Error"),
        "timing_summary": ("fit_seconds", "Fit + Prediction Time (s)"),
    }
    for name, (metric_key, ylabel) in aggregate_plot_specs.items():
        path = figure_dir / f"{name}.png"
        _plot_aggregate_metric_summary(
            all_stats,
            path,
            tuple(estimators),
            metric_key=metric_key,
            ylabel=ylabel,
            title=f"Double Gyre seed sweep: {ylabel}",
        )
        figures[name] = str(path)

    first = sample_summary or run_summary
    summary = {
        "artifact_type": "double_gyre_seed_sweep_benchmark",
        "flow": "double_gyre",
        "seed_start": int(seed_start),
        "seed_count": int(seed_count),
        "seeds": [int(seed_start + idx) for idx in range(seed_count)],
        "sample_seed_index": int(sample_seed_index),
        "sample_seed": int(seed_start + sample_seed_index),
        "center": list(map(float, center)),
        "time_horizon": float(T),
        "max_regression_order": int(max_regression_order),
        "optimized_gp_max_degree": int(optimized_gp_max_degree or max(6, max_regression_order)),
        "estimators": [
            {"key": key, "label": label} for key, label in estimators
        ],
        "baseline": first["baseline"],
        "analysis": {
            **first["analysis"],
            "seed_sweep_rule": (
                "each seed resamples the displayed local cloud; the exact center "
                "and finite-difference baseline are fixed"
            ),
            "deformation_plot_rule": (
                "only the selected sample seed writes the deformation/prediction panel"
            ),
        },
        "noise": first["noise"],
        "config": {
            **first["config"],
            "seed_start": int(seed_start),
            "seed_count": int(seed_count),
            "sample_seed_index": int(sample_seed_index),
        },
        "statistics": all_stats,
        "aggregate_statistics": aggregate_nested,
        "aggregate_stats_csv": str(aggregate_csv),
        "stats_csv": str(stats_csv),
        "runs": run_summaries,
        "figures": figures,
    }
    summary_json = save_json(output / "summary.json", summary)
    summary["summary_json"] = str(summary_json)
    _write_seed_sweep_summary_markdown(output / "summary.md", summary)
    return summary


def run_double_gyre_composed_benchmark(
    output_dir: str | Path,
    *,
    center: Sequence[float] = (1.0, 0.5),
    particle_count: int = 25,
    neighborhood_radius: float = 0.15,
    T: float = 15.0,
    dt: float = 0.5,
    seed: int = 41,
    baseline_radius: float = 1.0e-5,
    polynomial_orders: Sequence[int] = (2, 4),
    include_standard_lgr: bool = False,
    edmd_orders: Sequence[int] = (2, 4),
    edmd_regularization: float = 1.0e-8,
    edmd_feature_scale: float | None = None,
    gp_kernel_length_scale: float = 2.0,
    gp_regularization: float = 1.0e-8,
    condition_threshold: float = 1.0e14,
    flow_parameters: Mapping[str, float] | None = None,
    method: str = "RK45",
    rtol: float = 1.0e-9,
    atol: float = 1.0e-11,
    max_step: float | None = 0.02,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Compose short-step Double Gyre regressions and EDMD operators."""

    center_arr = _validate_center(center)
    if particle_count < 3:
        raise ValueError("particle_count must be at least 3")
    if neighborhood_radius <= 0.0:
        raise ValueError("neighborhood_radius must be positive")
    if T <= 0.0 or dt <= 0.0:
        raise ValueError("T and dt must be positive")
    step_count_float = T / dt
    step_count = int(round(step_count_float))
    if not np.isclose(step_count * dt, T):
        raise ValueError("T must be an integer multiple of dt")
    if baseline_radius <= 0.0:
        raise ValueError("baseline_radius must be positive")
    if edmd_regularization < 0.0:
        raise ValueError("edmd_regularization must be nonnegative")

    output = Path(output_dir)
    figure_dir = output / "figures"
    data_dir = output / "data"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    flow = DoubleGyre(parameters=dict(flow_parameters or {}))
    times = np.linspace(0.0, float(T), step_count + 1)
    feature_scale = float(neighborhood_radius if edmd_feature_scale is None else edmd_feature_scale)
    if feature_scale <= 0.0:
        raise ValueError("edmd_feature_scale must be positive")

    central_positions = _integrate_flow(
        flow,
        center_arr[None, :],
        times,
        domain=_DOMAIN,
        method=method,
        n_jobs=1,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )[0]
    true_stencil, true_step = _finite_difference_stencil(
        center_arr,
        baseline_radius,
        domain=_DOMAIN,
    )
    true_positions = _integrate_flow(
        flow,
        true_stencil,
        np.array([0.0, float(T)]),
        domain=_DOMAIN,
        method=method,
        n_jobs=n_jobs,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    true_F = _baseline_deformation_gradient(
        center_arr,
        true_stencil,
        true_positions[:, -1, :],
        method="finite_difference",
    )
    true_ftle = _ftle_from_F(true_F, float(T))
    variational_F, variational_positions = _integrate_variational_reference(
        flow,
        center_arr,
        times,
        method=method,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )

    polynomial_orders = tuple(int(order) for order in polynomial_orders)
    edmd_orders = tuple(int(order) for order in edmd_orders)
    for order in tuple(polynomial_orders) + tuple(edmd_orders):
        if order < 1:
            raise ValueError("polynomial/EDMD orders must be positive")
        term_count = len(PolynomialBasis(order=order, dim=_DIM).terms)
        if particle_count - 1 < term_count:
            raise ValueError(
                f"order {order} needs at least {term_count} non-center tracers; "
                f"got {particle_count - 1}"
            )

    rng = np.random.default_rng(seed)
    method_states: dict[str, dict[str, Any]] = {}
    if include_standard_lgr:
        method_states["regular_lgr_chain"] = _composition_state(
            "regular_lgr_chain",
            "1st order LGR chain",
            "lgr_chain",
            order=1,
        )
    for order in polynomial_orders:
        method_states[f"polynomial_order_{order}_chain"] = _composition_state(
            f"polynomial_order_{order}_chain",
            f"{_ordinal_label(order)} coordinate chain",
            "coordinate_chain",
            order=order,
        )
    method_states["rbf_gp_chain"] = _composition_state(
        "rbf_gp_chain",
        "RBF GP coordinate chain",
        "coordinate_chain",
        order=None,
    )

    edmd_states: dict[int, dict[str, Any]] = {
        order: _edmd_state(order, feature_scale)
        for order in edmd_orders
    }
    step_records: list[dict[str, Any]] = []
    sample_initial: np.ndarray | None = None
    sample_final: np.ndarray | None = None

    for step_index, (t0, t1) in enumerate(zip(times[:-1], times[1:])):
        center0 = central_positions[step_index]
        center1 = central_positions[step_index + 1]
        cloud0 = _sample_local_cloud(
            center0,
            neighborhood_radius,
            particle_count,
            rng=rng,
            domain=_DOMAIN,
        )
        interval_positions = _integrate_flow(
            flow,
            cloud0,
            np.array([t0, t1], dtype=float),
            domain=_DOMAIN,
            method=method,
            n_jobs=n_jobs,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
        )
        if step_index == 0:
            sample_initial = interval_positions[:, 0, :].copy()
            sample_final = interval_positions[:, -1, :].copy()
        z0 = interval_positions[1:, 0, :] - center0
        z1 = interval_positions[1:, -1, :] - center1
        X0 = z0.T
        X1 = z1.T

        if include_standard_lgr:
            start = time.perf_counter()
            lgr = _fit_standard_lgr_step(
                X0,
                X1,
                condition_threshold=condition_threshold,
            )
            elapsed = time.perf_counter() - start
            state = method_states["regular_lgr_chain"]
            _update_chain_state(
                state,
                lgr["F"],
                np.zeros((_DIM, _DIM, _DIM), dtype=float),
                bool(lgr["valid"]),
            )
            state["fit_seconds"] += float(elapsed)
            state["normalized_residuals"].append(
                float(lgr.get("normalized_residual", np.nan))
            )
            state["conditions"].append(float(lgr.get("condition_number", np.nan)))
            step_records.append({
                "step": int(step_index),
                "t0": float(t0),
                "t1": float(t1),
                "method": "regular_lgr_chain",
                "valid": bool(lgr["valid"]),
                "rms_residual": float(lgr.get("rms_residual", np.nan)),
                "normalized_residual": float(lgr.get("normalized_residual", np.nan)),
                "condition_number": float(lgr.get("condition_number", np.nan)),
                "fit_seconds": float(elapsed),
            })

        for order in polynomial_orders:
            key = f"polynomial_order_{order}_chain"
            start = time.perf_counter()
            local = LibraryDeformationRegression(
                PolynomialBasis(order=order, dim=_DIM),
                regularization=0.0,
                length_scale="rms",
                condition_threshold=condition_threshold,
            )(X0, X1)
            elapsed = time.perf_counter() - start
            state = method_states[key]
            _update_chain_state(state, local.F, local.hessian, local.valid)
            state["fit_seconds"] += float(elapsed)
            state["normalized_residuals"].append(
                float(local.normalized_residual)
                if local.normalized_residual is not None
                else float("nan")
            )
            state["conditions"].append(float(local.condition_number))
            step_records.append({
                "step": int(step_index),
                "t0": float(t0),
                "t1": float(t1),
                "method": key,
                "valid": bool(local.valid),
                "rms_residual": (
                    float(local.rms_residual) if local.rms_residual is not None else float("nan")
                ),
                "normalized_residual": (
                    float(local.normalized_residual)
                    if local.normalized_residual is not None
                    else float("nan")
                ),
                "condition_number": float(local.condition_number),
                "fit_seconds": float(elapsed),
            })

        start = time.perf_counter()
        gp_local = AnchoredGPDeformationRegression(
            kernel_length_scale=gp_kernel_length_scale,
            regularization=gp_regularization,
            signal_variance=1.0,
            length_scale="rms",
            condition_threshold=condition_threshold,
            prior_mean="linear",
            compute_hessian=True,
        )(X0, X1)
        elapsed = time.perf_counter() - start
        gp_state = method_states["rbf_gp_chain"]
        _update_chain_state(
            method_states["rbf_gp_chain"],
            gp_local.F,
            gp_local.hessian,
            gp_local.valid,
        )
        gp_state["fit_seconds"] += float(elapsed)
        gp_state["normalized_residuals"].append(
            float(gp_local.normalized_residual)
            if gp_local.normalized_residual is not None
            else float("nan")
        )
        gp_state["conditions"].append(float(gp_local.condition_number))
        step_records.append({
            "step": int(step_index),
            "t0": float(t0),
            "t1": float(t1),
            "method": "rbf_gp_chain",
            "valid": bool(gp_local.valid),
            "rms_residual": (
                float(gp_local.rms_residual) if gp_local.rms_residual is not None else float("nan")
            ),
            "normalized_residual": (
                float(gp_local.normalized_residual)
                if gp_local.normalized_residual is not None
                else float("nan")
            ),
            "condition_number": float(gp_local.condition_number),
            "fit_seconds": float(elapsed),
        })

        for order, state in edmd_states.items():
            start = time.perf_counter()
            edmd = _fit_polynomial_edmd(
                z0,
                z1,
                order=order,
                feature_scale=feature_scale,
                regularization=edmd_regularization,
                condition_threshold=condition_threshold,
            )
            elapsed = time.perf_counter() - start
            if edmd["valid"]:
                state["K_total"] = edmd["K"] @ state["K_total"]
                _compose_F_H_inplace(state, edmd["F"], edmd["H"])
            else:
                state["valid"] = False
            state["step_valid"].append(bool(edmd["valid"]))
            state["fit_seconds"] += float(elapsed)
            state["normalized_residuals"].append(
                float(edmd.get("normalized_residual", np.nan))
            )
            state["conditions"].append(float(edmd.get("condition_number", np.nan)))
            step_records.append({
                "step": int(step_index),
                "t0": float(t0),
                "t1": float(t1),
                "method": f"edmd_order_{order}",
                "valid": bool(edmd["valid"]),
                "rms_residual": float(edmd.get("rms_residual", np.nan)),
                "normalized_residual": float(edmd.get("normalized_residual", np.nan)),
                "condition_number": float(edmd.get("condition_number", np.nan)),
                "fit_seconds": float(elapsed),
            })

    final_rows: list[dict[str, Any]] = []
    F_arrays: dict[str, np.ndarray] = {}
    H_arrays: dict[str, np.ndarray] = {}
    for key, state in method_states.items():
        row = _composed_final_row(
            key,
            state["label"],
            state["kind"],
            state["F_total"],
            state["H_total"],
            true_F,
            float(T),
            state["valid"],
            step_count,
            state["fit_seconds"],
            state["normalized_residuals"],
            np.diff(times),
            state["conditions"],
        )
        final_rows.append(row)
        F_arrays[key] = state["F_total"]
        H_arrays[key] = state["H_total"]

    for order, state in edmd_states.items():
        F_k, H_k = _edmd_derivatives_from_K(
            state["K_total"],
            order=order,
            feature_scale=feature_scale,
        )
        chain_key = f"edmd_order_{order}_chain"
        k_key = f"edmd_order_{order}_K"
        chain_row = _composed_final_row(
            chain_key,
            f"{_ordinal_label(order)} EDMD chain",
            "edmd_chain",
            state["F_total"],
            state["H_total"],
            true_F,
            float(T),
            state["valid"],
            step_count,
            state["fit_seconds"],
            state["normalized_residuals"],
            np.diff(times),
            state["conditions"],
        )
        k_row = _composed_final_row(
            k_key,
            f"{_ordinal_label(order)} EDMD K composition",
            "edmd_K",
            F_k,
            H_k,
            true_F,
            float(T),
            state["valid"],
            step_count,
            state["fit_seconds"],
            state["normalized_residuals"],
            np.diff(times),
            state["conditions"],
        )
        k_row["F_chain_vs_K_error_fro"] = float(np.linalg.norm(state["F_total"] - F_k, ord="fro"))
        k_row["H_chain_vs_K_error_fro"] = float(np.linalg.norm(state["H_total"] - H_k))
        chain_row["F_chain_vs_K_error_fro"] = k_row["F_chain_vs_K_error_fro"]
        chain_row["H_chain_vs_K_error_fro"] = k_row["H_chain_vs_K_error_fro"]
        final_rows.extend([chain_row, k_row])
        F_arrays[chain_key] = state["F_total"]
        H_arrays[chain_key] = state["H_total"]
        F_arrays[k_key] = F_k
        H_arrays[k_key] = H_k

    stats_csv = output / "final_stats.csv"
    step_csv = output / "step_stats.csv"
    _write_stats_csv(stats_csv, final_rows)
    _write_stats_csv(step_csv, step_records)

    data_path = data_dir / "double_gyre_composed_benchmark.npz"
    _save_composed_data(
        data_path,
        times=times,
        central_positions=central_positions,
        variational_positions=variational_positions,
        sample_initial=sample_initial,
        sample_final=sample_final,
        true_F=true_F,
        variational_F=variational_F,
        true_ftle=true_ftle,
        final_rows=final_rows,
        F_arrays=F_arrays,
        H_arrays=H_arrays,
        edmd_states=edmd_states,
    )

    figures = {
        "trajectory": str(figure_dir / "trajectory_and_sample_cloud.png"),
        "F_error_summary": str(figure_dir / "F_error_summary.png"),
        "ftle_error_summary": str(figure_dir / "ftle_error_summary.png"),
    }
    if edmd_states:
        figures["H_comparison_summary"] = str(figure_dir / "H_comparison_summary.png")
    _plot_composed_trajectory(
        central_positions,
        sample_initial,
        sample_final,
        Path(figures["trajectory"]),
    )
    _plot_composed_metric(
        final_rows,
        Path(figures["F_error_summary"]),
        metric_key="F_error_fro",
        ylabel="F Frobenius Error",
        title="Composed Double Gyre F error",
    )
    _plot_composed_metric(
        final_rows,
        Path(figures["ftle_error_summary"]),
        metric_key="ftle_error_abs",
        ylabel="FTLE Absolute Error",
        title="Composed Double Gyre FTLE error",
    )
    if "H_comparison_summary" in figures:
        _plot_edmd_chain_k_comparison(
            final_rows,
            Path(figures["H_comparison_summary"]),
        )

    summary = {
        "artifact_type": "double_gyre_composed_benchmark",
        "flow": "double_gyre",
        "center": center_arr.tolist(),
        "time_horizon": float(T),
        "dt": float(dt),
        "step_count": int(step_count),
        "particle_count": int(particle_count),
        "training_particle_count": int(particle_count - 1),
        "neighborhood_radius": float(neighborhood_radius),
        "baseline": {
            "method": "finite_difference_no_resampling",
            "step": float(true_step),
            "F": true_F.tolist(),
            "ftle": float(true_ftle),
            "variational_F": variational_F.tolist(),
            "finite_difference_vs_variational_F_error": float(
                np.linalg.norm(true_F - variational_F, ord="fro")
            ),
        },
        "methods": final_rows,
        "step_stats_csv": str(step_csv),
        "final_stats_csv": str(stats_csv),
        "data": {"npz": str(data_path)},
        "figures": figures,
        "config": {
            "seed": int(seed),
            "include_standard_lgr": bool(include_standard_lgr),
            "polynomial_orders": list(polynomial_orders),
            "edmd_orders": list(edmd_orders),
            "edmd_regularization": float(edmd_regularization),
            "edmd_feature_scale": float(feature_scale),
            "gp_kernel_length_scale": float(gp_kernel_length_scale),
            "gp_regularization": float(gp_regularization),
            "condition_threshold": float(condition_threshold),
            "flow_parameters": dict(flow.parameters),
            "method": method,
            "rtol": float(rtol),
            "atol": float(atol),
            "max_step": None if max_step is None else float(max_step),
            "n_jobs": int(n_jobs),
        },
    }
    summary_json = save_json(output / "summary.json", summary)
    summary["summary_json"] = str(summary_json)
    _write_composed_summary_markdown(output / "summary.md", summary)
    return summary


def run_double_gyre_composed_dt_sweep_benchmark(
    output_dir: str | Path,
    *,
    dt_values: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
    center_count: int = 10,
    center_seed: int = 202,
    center_margin: float | None = None,
    particle_count: int = 25,
    neighborhood_radius: float = 0.15,
    T: float = 15.0,
    run_seed: int = 41,
    baseline_radius: float = 1.0e-5,
    polynomial_orders: Sequence[int] = (2, 4),
    gp_kernel_length_scale: float = 2.0,
    gp_regularization: float = 1.0e-8,
    condition_threshold: float = 1.0e14,
    flow_parameters: Mapping[str, float] | None = None,
    method: str = "RK45",
    rtol: float = 1.0e-9,
    atol: float = 1.0e-11,
    max_step: float | None = 0.02,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Sweep composition time step over random Double Gyre initial centers."""

    if center_count < 1:
        raise ValueError("center_count must be at least 1")
    if T <= 0.0:
        raise ValueError("T must be positive")
    dt_tuple = tuple(float(value) for value in dt_values)
    if not dt_tuple or any(value <= 0.0 for value in dt_tuple):
        raise ValueError("dt_values must contain positive values")
    for dt in dt_tuple:
        step_count_float = T / dt
        step_count = int(round(step_count_float))
        if not np.isclose(step_count * dt, T):
            raise ValueError("every dt must divide T into an integer number of steps")
    if neighborhood_radius <= 0.0:
        raise ValueError("neighborhood_radius must be positive")
    margin = float(neighborhood_radius if center_margin is None else center_margin)
    if margin < 0.0:
        raise ValueError("center_margin must be nonnegative")

    output = Path(output_dir)
    runs_dir = output / "runs"
    figure_dir = output / "figures"
    output.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    center_rng = np.random.default_rng(center_seed)
    centers = _sample_initial_centers(
        center_count,
        rng=center_rng,
        domain=_DOMAIN,
        margin=margin,
    )

    all_rows: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []
    estimators: tuple[tuple[str, str], ...] | None = None
    for center_index, center in enumerate(centers):
        center_dir = runs_dir / f"center_{center_index:04d}"
        for dt_index, dt in enumerate(dt_tuple):
            run_dir = center_dir / f"dt_{_format_dt_for_path(dt)}"
            run_summary = run_double_gyre_composed_benchmark(
                run_dir,
                center=center,
                particle_count=particle_count,
                neighborhood_radius=neighborhood_radius,
                T=T,
                dt=dt,
                seed=run_seed + center_index * 1009 + dt_index,
                baseline_radius=baseline_radius,
                include_standard_lgr=True,
                polynomial_orders=polynomial_orders,
                edmd_orders=(),
                gp_kernel_length_scale=gp_kernel_length_scale,
                gp_regularization=gp_regularization,
                condition_threshold=condition_threshold,
                flow_parameters=flow_parameters,
                method=method,
                rtol=rtol,
                atol=atol,
                max_step=max_step,
                n_jobs=n_jobs,
            )
            if estimators is None:
                estimators = tuple(
                    (str(row["method"]), str(row["label"]))
                    for row in run_summary["methods"]
                )
            run_summaries.append({
                "center_index": int(center_index),
                "center": center.tolist(),
                "dt": float(dt),
                "step_count": int(run_summary["step_count"]),
                "summary_json": run_summary["summary_json"],
                "final_stats_csv": run_summary["final_stats_csv"],
                "step_stats_csv": run_summary["step_stats_csv"],
                "data": run_summary["data"],
                "figures": run_summary["figures"],
            })
            for row in run_summary["methods"]:
                row_with_context = dict(row)
                row_with_context["dt"] = float(dt)
                row_with_context["dt_index"] = int(dt_index)
                row_with_context["step_count"] = int(run_summary["step_count"])
                row_with_context["center_index"] = int(center_index)
                row_with_context["center_x"] = float(center[0])
                row_with_context["center_y"] = float(center[1])
                row_with_context["run_summary_json"] = run_summary["summary_json"]
                all_rows.append(row_with_context)

    if estimators is None:
        raise RuntimeError("dt sweep did not produce any runs")

    aggregate_metrics = (
        "F_error_fro",
        "F_relative_error",
        "F_error_rmse",
        "ftle_error_abs",
        "ftle_error_signed",
        "integrated_normalized_residual",
        "max_step_condition_number",
        "fit_seconds",
    )
    aggregate_rows, aggregate_nested = _aggregate_dt_sweep_stats(
        all_rows,
        estimators,
        dt_tuple,
        aggregate_metrics,
    )

    stats_csv = output / "stats.csv"
    aggregate_csv = output / "aggregate_stats.csv"
    centers_csv = output / "centers.csv"
    _write_stats_csv(stats_csv, all_rows)
    _write_stats_csv(aggregate_csv, aggregate_rows)
    _write_stats_csv(
        centers_csv,
        [
            {
                "center_index": int(idx),
                "center_x": float(center[0]),
                "center_y": float(center[1]),
            }
            for idx, center in enumerate(centers)
        ],
    )

    figures = {
        "center_locations": str(figure_dir / "center_locations.png"),
        "F_error_by_dt": str(figure_dir / "F_error_by_dt.png"),
        "relative_F_error_by_dt": str(figure_dir / "relative_F_error_by_dt.png"),
        "ftle_error_by_dt": str(figure_dir / "ftle_error_by_dt.png"),
        "residual_by_dt": str(figure_dir / "residual_by_dt.png"),
        "timing_by_dt": str(figure_dir / "timing_by_dt.png"),
    }
    _plot_dt_sweep_centers(centers, Path(figures["center_locations"]))
    _plot_dt_sweep_metric(
        all_rows,
        Path(figures["F_error_by_dt"]),
        estimators,
        dt_tuple,
        metric_key="F_error_fro",
        ylabel="F Frobenius Error",
        title="Composed Double Gyre F error vs composition dt",
    )
    _plot_dt_sweep_metric(
        all_rows,
        Path(figures["relative_F_error_by_dt"]),
        estimators,
        dt_tuple,
        metric_key="F_relative_error",
        ylabel="Relative F Error",
        title="Composed Double Gyre relative F error vs composition dt",
    )
    _plot_dt_sweep_metric(
        all_rows,
        Path(figures["ftle_error_by_dt"]),
        estimators,
        dt_tuple,
        metric_key="ftle_error_abs",
        ylabel="FTLE Absolute Error",
        title="Composed Double Gyre FTLE error vs composition dt",
    )
    _plot_dt_sweep_metric(
        all_rows,
        Path(figures["residual_by_dt"]),
        estimators,
        dt_tuple,
        metric_key="integrated_normalized_residual",
        ylabel=r"Integrated normalized residual $\widetilde E(T)$",
        title="Dimensionless composition residual vs composition dt",
    )
    _plot_dt_sweep_metric(
        all_rows,
        Path(figures["timing_by_dt"]),
        estimators,
        dt_tuple,
        metric_key="fit_seconds",
        ylabel="Fit Time Per Run (s)",
        title="Regression fit timing vs composition dt",
    )

    summary = {
        "artifact_type": "double_gyre_composed_dt_sweep_benchmark",
        "flow": "double_gyre",
        "time_horizon": float(T),
        "dt_values": list(dt_tuple),
        "center_count": int(center_count),
        "center_seed": int(center_seed),
        "center_margin": float(margin),
        "centers": centers.tolist(),
        "particle_count": int(particle_count),
        "training_particle_count": int(particle_count - 1),
        "neighborhood_radius": float(neighborhood_radius),
        "estimators": [
            {"key": key, "label": label}
            for key, label in estimators
        ],
        "statistics": all_rows,
        "aggregate_statistics": aggregate_nested,
        "stats_csv": str(stats_csv),
        "aggregate_stats_csv": str(aggregate_csv),
        "centers_csv": str(centers_csv),
        "runs": run_summaries,
        "figures": figures,
        "config": {
            "dt_values": list(dt_tuple),
            "center_count": int(center_count),
            "center_seed": int(center_seed),
            "center_margin": float(margin),
            "run_seed": int(run_seed),
            "particle_count": int(particle_count),
            "neighborhood_radius": float(neighborhood_radius),
            "T": float(T),
            "baseline_radius": float(baseline_radius),
            "include_standard_lgr": True,
            "polynomial_orders": [int(order) for order in polynomial_orders],
            "edmd_orders": [],
            "gp_kernel_length_scale": float(gp_kernel_length_scale),
            "gp_regularization": float(gp_regularization),
            "condition_threshold": float(condition_threshold),
            "flow_parameters": dict(flow_parameters or {}),
            "method": method,
            "rtol": float(rtol),
            "atol": float(atol),
            "max_step": None if max_step is None else float(max_step),
            "n_jobs": int(n_jobs),
        },
    }
    summary_json = save_json(output / "summary.json", summary)
    summary["summary_json"] = str(summary_json)
    _write_dt_sweep_summary_markdown(output / "summary.md", summary)
    return summary


def _composition_state(
    key: str,
    label: str,
    kind: str,
    *,
    order: int | None,
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "kind": kind,
        "order": order,
        "F_total": np.eye(_DIM, dtype=float),
        "H_total": np.zeros((_DIM, _DIM, _DIM), dtype=float),
        "valid": True,
        "step_valid": [],
        "fit_seconds": 0.0,
        # Section 7 reports the dimensionless per-step residual rho / h.
        # Keep those values so the horizon metric can be the correctly
        # time-weighted RMS rather than a dimensional arithmetic mean.
        "normalized_residuals": [],
        "conditions": [],
    }


def _edmd_state(order: int, feature_scale: float) -> dict[str, Any]:
    basis = PolynomialBasis(order=order, dim=_DIM)
    n_features = len(basis.terms)
    state = _composition_state(
        f"edmd_order_{order}",
        f"{_ordinal_label(order)} EDMD",
        "edmd",
        order=order,
    )
    state.update({
        "basis": basis,
        "feature_scale": float(feature_scale),
        "K_total": np.eye(n_features, dtype=float),
    })
    return state


def _update_chain_state(
    state: dict[str, Any],
    F: np.ndarray | None,
    H: np.ndarray | None,
    valid: bool,
) -> None:
    state["step_valid"].append(bool(valid))
    if not valid or F is None or H is None or not (
        np.all(np.isfinite(F)) and np.all(np.isfinite(H))
    ):
        state["valid"] = False
        return
    _compose_F_H_inplace(state, F, H)


def _compose_F_H_inplace(
    state: dict[str, Any],
    F_step: np.ndarray,
    H_step: np.ndarray,
) -> None:
    F_prev = state["F_total"]
    H_prev = state["H_total"]
    H_new = (
        np.einsum("ip,pab->iab", F_step, H_prev)
        + np.einsum("ipq,pa,qb->iab", H_step, F_prev, F_prev)
    )
    state["F_total"] = F_step @ F_prev
    state["H_total"] = H_new


def _fit_standard_lgr_step(
    X0: np.ndarray,
    X1: np.ndarray,
    *,
    condition_threshold: float,
) -> dict[str, Any]:
    design = np.asarray(X0, dtype=float).T
    target = np.asarray(X1, dtype=float)
    if design.ndim != 2 or target.ndim != 2 or target.shape[1] != design.shape[0]:
        raise ValueError("X0 and X1 must have shape (dim, n_neighbors)")
    rank = int(np.linalg.matrix_rank(design))
    condition = float(np.linalg.cond(design)) if rank == _DIM else np.inf
    if rank < _DIM:
        return {
            "valid": False,
            "reason": "rank_deficient_design",
            "condition_number": condition,
        }
    if not np.isfinite(condition) or condition > condition_threshold:
        return {
            "valid": False,
            "reason": "ill_conditioned_design",
            "condition_number": condition,
        }
    F = PseudoinverseRegression()(X0, X1)
    predicted = F @ X0
    residual_vectors = (target - predicted).T
    if not (np.all(np.isfinite(F)) and np.all(np.isfinite(residual_vectors))):
        return {
            "valid": False,
            "reason": "non_finite_outputs",
            "condition_number": condition,
        }
    residual_norms = np.linalg.norm(residual_vectors, axis=1)
    rms = float(np.sqrt(np.mean(residual_norms**2)))
    h = float(np.sqrt(np.mean(np.sum(X0.T**2, axis=1))))
    return {
        "valid": True,
        "F": F,
        "condition_number": condition,
        "rank": rank,
        "rms_residual": rms,
        "normalized_residual": rms / h,
    }


def _fit_polynomial_edmd(
    z0: np.ndarray,
    z1: np.ndarray,
    *,
    order: int,
    feature_scale: float,
    regularization: float,
    condition_threshold: float,
) -> dict[str, Any]:
    basis = PolynomialBasis(order=order, dim=_DIM)
    terms = basis.terms
    n_features = len(terms)
    if z0.shape[0] < n_features:
        return {"valid": False, "reason": "insufficient_samples"}
    xi0 = np.asarray(z0, dtype=float) / feature_scale
    xi1 = np.asarray(z1, dtype=float) / feature_scale
    psi0 = basis.evaluate(xi0)
    psi1 = basis.evaluate(xi1)
    if not (np.all(np.isfinite(psi0)) and np.all(np.isfinite(psi1))):
        return {"valid": False, "reason": "non_finite_features"}
    rank = int(np.linalg.matrix_rank(psi0))
    condition = float(np.linalg.cond(psi0)) if rank == n_features else np.inf
    if rank < n_features:
        return {
            "valid": False,
            "reason": "rank_deficient_design",
            "condition_number": condition,
        }
    if not np.isfinite(condition) or condition > condition_threshold:
        return {
            "valid": False,
            "reason": "ill_conditioned_design",
            "condition_number": condition,
        }
    design = psi0
    target = psi1
    if regularization > 0.0:
        design = np.vstack([
            design,
            np.sqrt(regularization) * np.eye(n_features),
        ])
        target = np.vstack([
            target,
            np.zeros((n_features, n_features), dtype=float),
        ])
    try:
        K_t, *_ = np.linalg.lstsq(design, target, rcond=None)
    except np.linalg.LinAlgError:
        return {
            "valid": False,
            "reason": "solve_failed",
            "condition_number": condition,
        }
    K = K_t.T
    if not np.all(np.isfinite(K)):
        return {
            "valid": False,
            "reason": "non_finite_operator",
            "condition_number": condition,
        }
    predicted = psi0 @ K.T
    # The manuscript residual lives in physical displacement coordinates, not
    # in the lifted EDMD feature space. Read the predicted coordinate features
    # back out and scale them before forming rho / h.
    coordinate_columns = [terms.index((1, 0)), terms.index((0, 1))]
    predicted_z1 = predicted[:, coordinate_columns] * feature_scale
    residual_vectors = z1 - predicted_z1
    residual_norms = np.linalg.norm(residual_vectors, axis=1)
    rms = float(np.sqrt(np.mean(residual_norms**2)))
    h = float(np.sqrt(np.mean(np.sum(z0**2, axis=1))))
    F, H = _edmd_derivatives_from_K(K, order=order, feature_scale=feature_scale)
    return {
        "valid": True,
        "K": K,
        "F": F,
        "H": H,
        "basis_terms": terms,
        "condition_number": condition,
        "rank": rank,
        "rms_residual": rms,
        "normalized_residual": rms / h,
    }


def _edmd_derivatives_from_K(
    K: np.ndarray,
    *,
    order: int,
    feature_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    basis = PolynomialBasis(order=order, dim=_DIM)
    terms = basis.terms
    C = np.zeros((_DIM, len(terms)), dtype=float)
    C[0, terms.index((1, 0))] = 1.0
    C[1, terms.index((0, 1))] = 1.0
    d1 = basis.derivative(1)
    d2 = basis.derivative(2)
    F = C @ K @ d1.T
    H = np.einsum("im,abm->iab", C @ K, d2) / feature_scale
    return F, H


def _integrate_variational_reference(
    flow: DoubleGyre,
    center: np.ndarray,
    times: np.ndarray,
    *,
    method: str,
    rtol: float,
    atol: float,
    max_step: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    y0 = np.concatenate([center, np.eye(_DIM).ravel()])

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        state = y[:_DIM]
        Phi = y[_DIM:].reshape(_DIM, _DIM)
        dstate = flow.velocity(state, t)
        dPhi = flow.gradient(state, t) @ Phi
        return np.concatenate([dstate, dPhi.ravel()])

    kwargs: dict[str, float] = {"rtol": float(rtol), "atol": float(atol)}
    if max_step is not None:
        kwargs["max_step"] = float(max_step)
    sol = solve_ivp(
        rhs,
        (float(times[0]), float(times[-1])),
        y0,
        method=method,
        t_eval=times,
        **kwargs,
    )
    if not sol.success:
        raise RuntimeError(f"variational integration failed: {sol.message}")
    positions = sol.y[:_DIM].T
    F = sol.y[_DIM:, -1].reshape(_DIM, _DIM)
    return F, positions


def _composed_final_row(
    key: str,
    label: str,
    kind: str,
    F: np.ndarray,
    H: np.ndarray,
    true_F: np.ndarray,
    T: float,
    valid: bool,
    step_count: int,
    fit_seconds: float,
    normalized_residuals: Sequence[float],
    step_durations: Sequence[float],
    conditions: Sequence[float],
) -> dict[str, Any]:
    F_error = F - true_F
    F_norm = float(np.linalg.norm(true_F, ord="fro"))
    estimate_ftle = _ftle_from_F(F, T)
    true_ftle = _ftle_from_F(true_F, T)
    ftle_error = estimate_ftle - true_ftle
    normalized = np.asarray(normalized_residuals, dtype=float)
    durations = np.asarray(step_durations, dtype=float)
    if normalized.shape != durations.shape:
        raise ValueError(
            "normalized_residuals and step_durations must have the same shape"
        )
    residual_usable = (
        np.isfinite(normalized)
        & np.isfinite(durations)
        & (durations > 0.0)
    )
    finite_conditions = np.asarray(conditions, dtype=float)
    return {
        "method": key,
        "label": label,
        "kind": kind,
        "valid": bool(valid and np.all(np.isfinite(F)) and np.all(np.isfinite(H))),
        "step_count": int(step_count),
        "valid_step_count": int(residual_usable.sum()),
        "F_error_fro": float(np.linalg.norm(F_error, ord="fro")),
        "F_relative_error": float(np.linalg.norm(F_error, ord="fro") / (F_norm + np.finfo(float).eps)),
        "F_error_rmse": float(np.linalg.norm(F_error, ord="fro") / np.sqrt(true_F.size)),
        "F_estimate_fro": float(np.linalg.norm(F, ord="fro")),
        "F_true_fro": F_norm,
        "F_det": float(np.linalg.det(F)),
        "F_true_det": float(np.linalg.det(true_F)),
        "ftle_estimate": float(estimate_ftle),
        "ftle_true": float(true_ftle),
        "ftle_error_signed": float(ftle_error),
        "ftle_error_abs": float(abs(ftle_error)),
        "H_fro": float(np.linalg.norm(H)),
        "fit_seconds": float(fit_seconds),
        # The paper's reported residual: E-tilde(T), the step-length-weighted
        # RMS of rho / h. It is invariant under a common change of length
        # units, unlike the historical mean of dimensional step RMS values.
        "integrated_normalized_residual": _weighted_rms(
            normalized, durations
        ),
        "max_step_condition_number": _finite_max(finite_conditions),
    }


def _finite_mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size else float("nan")


def _weighted_rms(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted RMS over finite, positive-duration local residuals."""

    usable = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0.0)
    )
    if not np.any(usable):
        return float("nan")
    denominator = float(np.sum(weights[usable]))
    return float(np.sqrt(np.sum(weights[usable] * values[usable] ** 2) / denominator))


def _finite_max(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.max(finite)) if finite.size else float("nan")


def _save_composed_data(
    path: Path,
    *,
    times: np.ndarray,
    central_positions: np.ndarray,
    variational_positions: np.ndarray,
    sample_initial: np.ndarray | None,
    sample_final: np.ndarray | None,
    true_F: np.ndarray,
    variational_F: np.ndarray,
    true_ftle: float,
    final_rows: Sequence[Mapping[str, Any]],
    F_arrays: Mapping[str, np.ndarray],
    H_arrays: Mapping[str, np.ndarray],
    edmd_states: Mapping[int, Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    method_keys = [str(row["method"]) for row in final_rows]
    F_stack = np.stack([F_arrays[key] for key in method_keys], axis=0)
    H_stack = np.stack([H_arrays[key] for key in method_keys], axis=0)
    arrays: dict[str, Any] = {
        "times": times,
        "central_positions": central_positions,
        "variational_positions": variational_positions,
        "sample_initial": np.empty((0, _DIM)) if sample_initial is None else sample_initial,
        "sample_final": np.empty((0, _DIM)) if sample_final is None else sample_final,
        "true_F": true_F,
        "variational_F": variational_F,
        "true_ftle": np.asarray(true_ftle, dtype=float),
        "method_keys": np.asarray(method_keys),
        "method_labels": np.asarray([str(row["label"]) for row in final_rows]),
        "F_totals": F_stack,
        "H_totals": H_stack,
    }
    for order, state in edmd_states.items():
        arrays[f"K_total_order_{order}"] = state["K_total"]
    np.savez_compressed(path, **arrays)


def _plot_composed_trajectory(
    central_positions: np.ndarray,
    sample_initial: np.ndarray | None,
    sample_final: np.ndarray | None,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    ax.plot(
        central_positions[:, 0],
        central_positions[:, 1],
        color="#1f2937",
        linewidth=2.0,
        label="central trajectory",
    )
    ax.scatter(
        central_positions[0, 0],
        central_positions[0, 1],
        marker="*",
        s=130,
        color="#f2c94c",
        edgecolors="#1f2937",
        label="start",
        zorder=4,
    )
    ax.scatter(
        central_positions[-1, 0],
        central_positions[-1, 1],
        marker="s",
        s=60,
        color="#d62728",
        label="end",
        zorder=4,
    )
    if sample_initial is not None and sample_final is not None:
        ax.scatter(sample_initial[:, 0], sample_initial[:, 1], s=14, color="#8a8f98", alpha=0.7, label="first local cloud")
        ax.scatter(sample_final[:, 0], sample_final[:, 1], s=14, color="#1f77b4", alpha=0.75, label="first cloud after dt")
    ax.set_xlim(_DOMAIN[0, 0], _DOMAIN[0, 1])
    ax.set_ylim(_DOMAIN[1, 0], _DOMAIN[1, 1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(color="#e7ebf0", linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Double Gyre central trajectory and first resampled cloud")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_composed_metric(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    metric_key: str,
    ylabel: str,
    title: str,
) -> None:
    labels = [str(row["label"]) for row in rows]
    values = np.asarray([float(row.get(metric_key, np.nan)) for row in rows], dtype=float)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(11.0, 4.8), constrained_layout=True)
    ax.bar(x, np.maximum(values, 1.0e-15), color=plt.get_cmap("tab20")(x % 20), edgecolor="#2f343b", linewidth=0.7)
    ax.set_yscale("log")
    finite = values[np.isfinite(values) & (values > 0.0)]
    if finite.size:
        ax.set_ylim(max(float(np.min(finite)) / 20.0, 1.0e-16), float(np.max(finite)) * 30.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", which="both", color="#d8dde6", linewidth=0.6, alpha=0.85)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_edmd_chain_k_comparison(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    k_rows = [row for row in rows if row["kind"] == "edmd_K"]
    labels = [str(row["label"]).replace(" composition", "") for row in k_rows]
    F_values = np.asarray([float(row.get("F_chain_vs_K_error_fro", np.nan)) for row in k_rows])
    H_values = np.asarray([float(row.get("H_chain_vs_K_error_fro", np.nan)) for row in k_rows])
    x = np.arange(len(k_rows))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.0, 4.6), constrained_layout=True)
    ax.bar(x - width / 2, np.maximum(F_values, 1.0e-15), width, label="F chain vs K")
    ax.bar(x + width / 2, np.maximum(H_values, 1.0e-15), width, label="H chain vs K")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Frobenius Difference")
    ax.set_title("EDMD K composition vs derivative chain-rule composition")
    ax.grid(axis="y", which="both", color="#d8dde6", linewidth=0.6, alpha=0.85)
    ax.legend(frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _write_composed_summary_markdown(
    path: Path,
    summary: Mapping[str, Any],
) -> None:
    baseline = summary["baseline"]
    lines = [
        "# Double Gyre Composed Benchmark",
        "",
        (
            f"Center: `({summary['center'][0]:.6g}, {summary['center'][1]:.6g})`; "
            f"`T={summary['time_horizon']:.6g}`, `dt={summary['dt']:.6g}`, "
            f"`{summary['step_count']}` composition steps."
        ),
        (
            f"Each step resamples `{summary['particle_count']}` local tracers "
            f"inside radius `{summary['neighborhood_radius']:.6g}` around the "
            "central trajectory."
        ),
        (
            f"Reference F uses no-resampling finite differences with step "
            f"`{baseline['step']:.6g}`; FTLE `{baseline['ftle']:.6g}`."
        ),
        (
            f"Finite-difference vs variational F error: "
            f"`{baseline['finite_difference_vs_variational_F_error']:.6g}`."
        ),
        "",
        "| method | kind | F error | relative F error | FTLE error | H norm | integrated normalized residual E_tilde(T) | max condition | fit seconds |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["methods"]:
        lines.append(
            f"| {row['label']} | {row['kind']} | "
            f"{row['F_error_fro']:.6g} | "
            f"{row['F_relative_error']:.6g} | "
            f"{row['ftle_error_abs']:.6g} | "
            f"{row['H_fro']:.6g} | "
            f"{row['integrated_normalized_residual']:.6g} | "
            f"{row['max_step_condition_number']:.6g} | "
            f"{row['fit_seconds']:.6g} |"
        )
    edmd_k_rows = [row for row in summary["methods"] if row["kind"] == "edmd_K"]
    if edmd_k_rows:
        lines.extend(["", "EDMD chain-rule vs K-composition differences:"])
        for row in edmd_k_rows:
            lines.append(
                f"- `{row['label']}`: "
                f"F `{row.get('F_chain_vs_K_error_fro', np.nan):.6g}`, "
                f"H `{row.get('H_chain_vs_K_error_fro', np.nan):.6g}`"
            )
    lines.extend(["", "Figures:"])
    for name, figure_path in summary["figures"].items():
        lines.append(f"- `{name}`: `{figure_path}`")
    lines.extend([
        "",
        "Data:",
        f"- `npz`: `{summary['data']['npz']}`",
        f"- `final_stats_csv`: `{summary['final_stats_csv']}`",
        f"- `step_stats_csv`: `{summary['step_stats_csv']}`",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_center(center: Sequence[float]) -> np.ndarray:
    arr = np.asarray(center, dtype=float)
    if arr.shape != (_DIM,) or not np.all(np.isfinite(arr)):
        raise ValueError("center must contain two finite coordinates")
    lows = _DOMAIN[:, 0]
    highs = _DOMAIN[:, 1]
    if np.any(arr < lows) or np.any(arr > highs):
        raise ValueError("center must lie inside the Double Gyre domain [0, 2] x [0, 1]")
    return arr


def _sample_initial_centers(
    count: int,
    *,
    rng: np.random.Generator,
    domain: np.ndarray,
    margin: float,
) -> np.ndarray:
    lows = np.asarray(domain[:, 0], dtype=float) + margin
    highs = np.asarray(domain[:, 1], dtype=float) - margin
    if np.any(lows >= highs):
        raise ValueError("center_margin leaves no valid Double Gyre sampling region")
    return rng.uniform(lows, highs, size=(count, _DIM))


def _format_dt_for_path(dt: float) -> str:
    return f"{float(dt):.8g}".replace("-", "m").replace(".", "p")


def _sample_local_cloud(
    center: np.ndarray,
    radius: float,
    count: int,
    *,
    rng: np.random.Generator,
    domain: np.ndarray,
) -> np.ndarray:
    points = np.empty((count, _DIM), dtype=float)
    points[0] = center
    filled = 1
    lows = domain[:, 0]
    highs = domain[:, 1]
    max_batches = 10_000
    batch = max(256, count * 4)
    for _ in range(max_batches):
        if filled >= count:
            break
        r = radius * np.sqrt(rng.random(batch))
        theta = rng.uniform(0.0, 2.0 * np.pi, size=batch)
        candidates = center + np.column_stack([r * np.cos(theta), r * np.sin(theta)])
        in_domain = np.all((candidates >= lows) & (candidates <= highs), axis=1)
        candidates = candidates[in_domain]
        take = min(count - filled, candidates.shape[0])
        if take:
            points[filled:filled + take] = candidates[:take]
            filled += take
    if filled < count:
        raise RuntimeError(
            "could not sample enough in-domain local cloud particles; "
            "use a smaller radius or move the center away from the boundary"
        )
    return points


def _centered_grid(
    center: np.ndarray,
    radius: float,
    grid_size: int,
    *,
    domain: np.ndarray,
) -> tuple[np.ndarray, float]:
    if radius <= 0.0:
        raise ValueError("baseline_radius must be positive")
    lows = domain[:, 0]
    highs = domain[:, 1]
    boundary_distance = np.min(np.minimum(center - lows, highs - center))
    effective_radius = min(float(radius), float(boundary_distance))
    if effective_radius <= np.finfo(float).eps:
        raise ValueError("center is too close to the domain boundary for a centered baseline grid")
    offsets = np.linspace(-effective_radius, effective_radius, grid_size)
    grid_x, grid_y = np.meshgrid(offsets, offsets, indexing="xy")
    points = center + np.column_stack([grid_x.ravel(), grid_y.ravel()])
    return points, effective_radius


def _finite_difference_stencil(
    center: np.ndarray,
    step: float,
    *,
    domain: np.ndarray,
) -> tuple[np.ndarray, float]:
    if step <= 0.0:
        raise ValueError("baseline_radius must be positive")
    lows = domain[:, 0]
    highs = domain[:, 1]
    boundary_distance = np.min(np.minimum(center - lows, highs - center))
    effective_step = min(float(step), float(boundary_distance))
    if effective_step <= np.finfo(float).eps:
        raise ValueError(
            "center is too close to the domain boundary for a symmetric finite-difference baseline"
        )
    points = np.array([
        center,
        center + np.array([effective_step, 0.0]),
        center - np.array([effective_step, 0.0]),
        center + np.array([0.0, effective_step]),
        center - np.array([0.0, effective_step]),
    ], dtype=float)
    return points, effective_step


def _integrate_flow(
    flow: DoubleGyre,
    points: np.ndarray,
    times: np.ndarray,
    *,
    domain: np.ndarray,
    method: str,
    n_jobs: int,
    rtol: float,
    atol: float,
    max_step: float | None,
) -> np.ndarray:
    if max_step is not None and max_step <= 0.0:
        raise ValueError("max_step must be positive when provided")
    solve_kwargs: dict[str, float] = {"rtol": float(rtol), "atol": float(atol)}
    if max_step is not None:
        solve_kwargs["max_step"] = float(max_step)
    positions = flow.integrate_trajectories(
        points,
        times,
        method=method,
        n_jobs=n_jobs,
        **solve_kwargs,
    )
    return _clip_domain(positions, domain)


def _apply_synthetic_noise(
    positions: np.ndarray,
    *,
    std: float,
    mode: str,
    rng: np.random.Generator,
    domain: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    observed = np.asarray(positions, dtype=float).copy()
    applied_noise = np.zeros_like(observed)
    if std <= 0.0 or mode == "none":
        return observed, applied_noise
    if mode not in {"final", "all"}:
        raise ValueError("noise_mode must be 'none', 'final', or 'all'")

    time_indices = [observed.shape[1] - 1] if mode == "final" else list(range(observed.shape[1]))
    requested_noise = rng.normal(
        0.0,
        float(std),
        size=(observed.shape[0], len(time_indices), observed.shape[2]),
    )
    observed[:, time_indices, :] += requested_noise
    observed = _clip_domain(observed, domain)
    observed[0, 0, :] = positions[0, 0, :]
    applied_noise = observed - positions
    return observed, applied_noise


def _clip_domain(values: np.ndarray, domain: np.ndarray) -> np.ndarray:
    lows = domain[:, 0]
    highs = domain[:, 1]
    return np.clip(values, lows, highs)


def _baseline_deformation_gradient(
    center: np.ndarray,
    baseline_initial: np.ndarray,
    baseline_final: np.ndarray,
    *,
    method: str,
) -> np.ndarray:
    center_index = int(np.argmin(np.linalg.norm(baseline_initial - center, axis=1)))
    center_final = baseline_final[center_index]
    if method == "finite_difference":
        if baseline_initial.shape[0] != 5 or center_index != 0:
            raise ValueError("finite-difference baseline expects center plus four axis stencil points")
        F = np.empty((_DIM, _DIM), dtype=float)
        x_denominator = baseline_initial[1, 0] - baseline_initial[2, 0]
        y_denominator = baseline_initial[3, 1] - baseline_initial[4, 1]
        if (
            abs(x_denominator) <= np.finfo(float).eps
            or abs(y_denominator) <= np.finfo(float).eps
        ):
            raise ValueError("finite-difference baseline stencil is degenerate")
        F[:, 0] = (baseline_final[1] - baseline_final[2]) / x_denominator
        F[:, 1] = (baseline_final[3] - baseline_final[4]) / y_denominator
        if not np.all(np.isfinite(F)):
            raise ValueError("baseline deformation gradient contains non-finite values")
        return F
    if method != "grid_affine":
        raise ValueError(f"unsupported baseline method: {method!r}")
    X0 = (baseline_initial - center).T
    X1 = (baseline_final - center_final).T
    if np.linalg.matrix_rank(X0) < _DIM:
        raise ValueError("baseline grid is rank deficient")
    F = PseudoinverseRegression()(X0, X1)
    if not np.all(np.isfinite(F)):
        raise ValueError("baseline deformation gradient contains non-finite values")
    return F


def _save_data_artifact(
    path: Path,
    *,
    clean_positions: np.ndarray,
    observed_positions: np.ndarray,
    applied_noise: np.ndarray,
    baseline_positions: np.ndarray,
    baseline_F: np.ndarray,
    baseline_ftle: float,
    times: np.ndarray,
    center: np.ndarray,
    domain: np.ndarray,
    outputs: Sequence[Any],
    flow_parameters: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    predictions = np.stack([estimator.predicted for estimator in outputs], axis=0)
    F_estimates = np.stack([
        estimator.F
        if estimator.F is not None
        else np.full((_DIM, _DIM), np.nan, dtype=float)
        for estimator in outputs
    ], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        clean_positions=clean_positions,
        observed_positions=observed_positions,
        applied_noise=applied_noise,
        initial=observed_positions[:, 0, :],
        final=observed_positions[:, -1, :],
        clean_initial=clean_positions[:, 0, :],
        clean_final=clean_positions[:, -1, :],
        baseline_positions=baseline_positions,
        baseline_initial=baseline_positions[:, 0, :],
        baseline_final=baseline_positions[:, -1, :],
        baseline_F=baseline_F,
        baseline_ftle=np.asarray(baseline_ftle, dtype=float),
        times=times,
        center=center,
        domain=domain,
        estimator_keys=np.asarray([estimator.key for estimator in outputs]),
        estimator_labels=np.asarray([estimator.label for estimator in outputs]),
        predictions=predictions,
        F_estimates=F_estimates,
        flow_parameters=np.asarray(json.dumps(dict(flow_parameters))),
        config=np.asarray(json.dumps(dict(config))),
    )


def _plot_metric_summary(
    stats: list[dict[str, Any]],
    output_path: Path,
    estimators: tuple[tuple[str, str], ...],
    *,
    metric_key: str,
    ylabel: str,
    title: str,
) -> None:
    labels = {key: label for key, label in estimators}
    colors = _estimator_colors(estimators)
    values = np.asarray([
        next(
            (
                row.get(metric_key, np.nan)
                for row in stats
                if row["estimator"] == key
            ),
            np.nan,
        )
        for key, _ in estimators
    ], dtype=float)
    x = np.arange(len(estimators))
    y = np.maximum(values, 1.0e-15)

    fig, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    ax.bar(
        x,
        y,
        color=[colors[key] for key, _ in estimators],
        edgecolor="#2f343b",
        linewidth=0.7,
    )
    ax.set_yscale("log")
    finite = y[np.isfinite(y) & (y > 0.0)]
    if finite.size:
        ax.set_ylim(max(float(np.min(finite)) / 20.0, 1.0e-16), float(np.max(finite)) * 30.0)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[key] for key, _ in estimators], rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", which="both", color="#d8dde6", linewidth=0.6, alpha=0.85)
    for idx, value in enumerate(values):
        if np.isfinite(value):
            ax.text(
                idx,
                max(value, 1.0e-15) * 1.35,
                f"{value:.1e}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _aggregate_seed_sweep_stats(
    stats: list[dict[str, Any]],
    estimators: tuple[tuple[str, str], ...],
    metric_keys: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    nested: dict[str, Any] = {}
    for estimator_key, label in estimators:
        estimator_rows = [
            row for row in stats
            if row["estimator"] == estimator_key
        ]
        nested[estimator_key] = {"label": label, "metrics": {}}
        for metric_key in metric_keys:
            values = np.asarray([
                row.get(metric_key, np.nan) for row in estimator_rows
            ], dtype=float)
            summary = _metric_distribution(values)
            row = {
                "estimator": estimator_key,
                "label": label,
                "metric": metric_key,
                **summary,
            }
            rows.append(row)
            nested[estimator_key]["metrics"][metric_key] = summary
    return rows, nested


def _aggregate_dt_sweep_stats(
    stats: list[dict[str, Any]],
    estimators: tuple[tuple[str, str], ...],
    dt_values: Sequence[float],
    metric_keys: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    nested: dict[str, Any] = {}
    for dt in dt_values:
        dt_key = f"{float(dt):.12g}"
        nested[dt_key] = {}
        for estimator_key, label in estimators:
            estimator_rows = [
                row for row in stats
                if np.isclose(float(row["dt"]), float(dt))
                and row["method"] == estimator_key
            ]
            nested[dt_key][estimator_key] = {"label": label, "metrics": {}}
            for metric_key in metric_keys:
                values = np.asarray([
                    row.get(metric_key, np.nan) for row in estimator_rows
                ], dtype=float)
                summary = _metric_distribution(values)
                rows.append({
                    "dt": float(dt),
                    "method": estimator_key,
                    "label": label,
                    "metric": metric_key,
                    **summary,
                })
                nested[dt_key][estimator_key]["metrics"][metric_key] = summary
    return rows, nested


def _metric_distribution(values: np.ndarray) -> dict[str, float | int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        "median": float(np.median(finite)),
        "q25": float(np.percentile(finite, 25.0)),
        "q75": float(np.percentile(finite, 75.0)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def _plot_aggregate_metric_summary(
    stats: list[dict[str, Any]],
    output_path: Path,
    estimators: tuple[tuple[str, str], ...],
    *,
    metric_key: str,
    ylabel: str,
    title: str,
) -> None:
    labels = {key: label for key, label in estimators}
    colors = _estimator_colors(estimators)
    means = []
    stds = []
    for key, _ in estimators:
        values = np.asarray([
            row.get(metric_key, np.nan)
            for row in stats
            if row["estimator"] == key
        ], dtype=float)
        summary = _metric_distribution(values)
        means.append(float(summary["mean"]))
        stds.append(float(summary["std"]))

    x = np.arange(len(estimators))
    y = np.maximum(np.asarray(means), 1.0e-15)
    yerr = np.asarray(stds, dtype=float)

    fig, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    ax.bar(
        x,
        y,
        yerr=yerr,
        color=[colors[key] for key, _ in estimators],
        edgecolor="#2f343b",
        linewidth=0.7,
        capsize=3,
    )
    ax.set_yscale("log")
    finite_y = y[np.isfinite(y) & (y > 0.0)]
    finite_top = np.nanmax(y + np.where(np.isfinite(yerr), yerr, 0.0))
    if finite_y.size and np.isfinite(finite_top):
        ax.set_ylim(max(float(np.min(finite_y)) / 20.0, 1.0e-16), finite_top * 30.0)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[key] for key, _ in estimators], rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", which="both", color="#d8dde6", linewidth=0.6, alpha=0.85)
    for idx, value in enumerate(means):
        if np.isfinite(value):
            ax.text(
                idx,
                max(value, 1.0e-15) * 1.35,
                f"{value:.1e}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_dt_sweep_centers(
    centers: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        s=46,
        color="#4c78a8",
        edgecolors="#1f2937",
        linewidths=0.7,
    )
    for idx, center in enumerate(centers):
        ax.text(
            center[0],
            center[1],
            f"{idx}",
            fontsize=7,
            ha="center",
            va="center",
            color="white",
        )
    ax.set_xlim(_DOMAIN[0, 0], _DOMAIN[0, 1])
    ax.set_ylim(_DOMAIN[1, 0], _DOMAIN[1, 1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Random Double Gyre initial centers")
    ax.grid(color="#e7ebf0", linewidth=0.6)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_dt_sweep_metric(
    stats: list[dict[str, Any]],
    output_path: Path,
    estimators: tuple[tuple[str, str], ...],
    dt_values: Sequence[float],
    *,
    metric_key: str,
    ylabel: str,
    title: str,
) -> None:
    colors = _estimator_colors(estimators)
    dt_array = np.asarray(dt_values, dtype=float)
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    finite_values: list[float] = []
    for key, label in estimators:
        means: list[float] = []
        stds: list[float] = []
        for dt in dt_array:
            values = np.asarray([
                row.get(metric_key, np.nan)
                for row in stats
                if row["method"] == key and np.isclose(float(row["dt"]), float(dt))
            ], dtype=float)
            summary = _metric_distribution(values)
            means.append(float(summary["mean"]))
            stds.append(float(summary["std"]))
        mean_arr = np.asarray(means, dtype=float)
        std_arr = np.asarray(stds, dtype=float)
        finite_values.extend(
            float(value)
            for value in mean_arr + np.where(np.isfinite(std_arr), std_arr, 0.0)
            if np.isfinite(value) and value > 0.0
        )
        ax.errorbar(
            dt_array,
            np.maximum(mean_arr, 1.0e-15),
            yerr=std_arr,
            marker="o",
            linewidth=1.8,
            capsize=3,
            color=colors[key],
            label=label,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(dt_array)
    ax.set_xticklabels([f"{dt:.3g}" for dt in dt_array])
    if finite_values:
        ax.set_ylim(
            max(min(finite_values) / 20.0, 1.0e-16),
            max(finite_values) * 30.0,
        )
    ax.set_xlabel("composition dt")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="both", which="both", color="#d8dde6", linewidth=0.6, alpha=0.85)
    ax.legend(frameon=False, fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _write_summary_markdown(path: Path, summary: Mapping[str, Any]) -> None:
    stats = list(summary["statistics"])
    config = summary["config"]
    baseline = summary["baseline"]
    if baseline["method"] == "finite_difference":
        baseline_line = (
            "Baseline: centered finite differences using the center plus "
            f"`x +/- {baseline['step_effective']:.6g}` and "
            f"`y +/- {baseline['step_effective']:.6g}` particles."
        )
    else:
        baseline_line = (
            f"Baseline grid: `{baseline['grid_size']} x {baseline['grid_size']}` "
            f"with effective radius `{baseline['radius_effective']:.6g}`."
        )
    lines = [
        "# Double Gyre Local Benchmark",
        "",
        (
            f"Center: `({summary['center'][0]:.6g}, {summary['center'][1]:.6g})`; "
            f"time horizon: `{summary['time_horizon']:.6g}`."
        ),
        (
            f"Particle count: `{config['particle_count']}` including the inserted "
            "analysis center at particle `0`."
        ),
        (
            f"Local cloud radius: `{config['neighborhood_radius']:.6g}`; "
            f"{baseline_line}"
        ),
        (
            f"Baseline FTLE: `{baseline['ftle']:.6g}` from "
            f"`{baseline['method']}`."
        ),
        (
            f"Synthetic noise: std `{summary['noise']['std']:.6g}`, mode "
            f"`{summary['noise']['mode']}`, clipped to the Double Gyre domain."
        ),
        (
            f"Polynomial library regressions are included through "
            f"{_ordinal_label(int(summary['max_regression_order']))}."
        ),
        (
            "Endpoint residuals are in-sample fit residuals: every displayed "
            "non-center particle is used in the central regression."
        ),
        "",
        "| estimator | endpoint fit RMSE | normalized endpoint RMSE | F error | relative F error | FTLE estimate | FTLE error | fit seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary["estimators"]:
        key = str(item["key"])
        row = next((entry for entry in stats if entry["estimator"] == key), None)
        if row is None:
            continue
        lines.append(
            f"| {item['label']} | "
            f"{row['endpoint_fit_rmse']:.6g} | "
            f"{row['endpoint_fit_normalized_rmse']:.6g} | "
            f"{row['F_error_fro']:.6g} | "
            f"{row['F_relative_error']:.6g} | "
            f"{row.get('ftle_estimate', np.nan):.6g} | "
            f"{row.get('ftle_error_abs', np.nan):.6g} | "
            f"{row.get('fit_seconds', np.nan):.6g} |"
        )
    lines.extend(["", "Figures:"])
    for name, figure_path in summary["figures"].items():
        lines.append(f"- `{name}`: `{figure_path}`")
    lines.extend([
        "",
        "Data:",
        f"- `npz`: `{summary['data']['npz']}`",
        f"- `stats_csv`: `{summary['stats_csv']}`",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_seed_sweep_summary_markdown(
    path: Path,
    summary: Mapping[str, Any],
) -> None:
    config = summary["config"]
    baseline = summary["baseline"]
    aggregate = summary["aggregate_statistics"]
    lines = [
        "# Double Gyre Seed Sweep Benchmark",
        "",
        (
            f"Seeds: `{summary['seed_start']}` through "
            f"`{summary['seed_start'] + summary['seed_count'] - 1}` "
            f"(`{summary['seed_count']}` local clouds)."
        ),
        (
            f"Center: `({summary['center'][0]:.6g}, {summary['center'][1]:.6g})`; "
            f"time horizon: `{summary['time_horizon']:.6g}`."
        ),
        (
            f"Particle count: `{config['particle_count']}` including center particle `0`; "
            f"each regression uses `{config['particle_count'] - 1}` non-center particles."
        ),
        (
            f"Local cloud radius: `{config['neighborhood_radius']:.6g}`; "
            f"baseline method: `{baseline['method']}` with step "
            f"`{baseline['step_effective']:.6g}`."
        ),
        (
            f"Only seed `{summary['sample_seed']}` writes the deformation/prediction panel."
        ),
        "",
        "| estimator | endpoint RMSE mean +/- std | normalized endpoint RMSE mean +/- std | F error mean +/- std | relative F error mean +/- std | FTLE error mean +/- std | time mean +/- std (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary["estimators"]:
        key = str(item["key"])
        metrics = aggregate[key]["metrics"]
        rmse = metrics["endpoint_fit_rmse"]
        normalized_rmse = metrics["endpoint_fit_normalized_rmse"]
        f_error = metrics["F_error_fro"]
        f_relative = metrics["F_relative_error"]
        ftle = metrics["ftle_error_abs"]
        seconds = metrics["fit_seconds"]
        lines.append(
            f"| {item['label']} | "
            f"{rmse['mean']:.6g} +/- {rmse['std']:.3g} | "
            f"{normalized_rmse['mean']:.6g} +/- {normalized_rmse['std']:.3g} | "
            f"{f_error['mean']:.6g} +/- {f_error['std']:.3g} | "
            f"{f_relative['mean']:.6g} +/- {f_relative['std']:.3g} | "
            f"{ftle['mean']:.6g} +/- {ftle['std']:.3g} | "
            f"{seconds['mean']:.6g} +/- {seconds['std']:.3g} |"
        )
    lines.extend(["", "Figures:"])
    for name, figure_path in summary["figures"].items():
        if figure_path is not None:
            lines.append(f"- `{name}`: `{figure_path}`")
    lines.extend([
        "",
        "Data:",
        f"- `stats_csv`: `{summary['stats_csv']}`",
        f"- `aggregate_stats_csv`: `{summary['aggregate_stats_csv']}`",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_dt_sweep_summary_markdown(
    path: Path,
    summary: Mapping[str, Any],
) -> None:
    aggregate = summary["aggregate_statistics"]
    config = summary["config"]
    lines = [
        "# Double Gyre Composed dt Sweep",
        "",
        (
            f"`T={summary['time_horizon']:.6g}` over `{summary['center_count']}` "
            "random initial centers."
        ),
        (
            f"dt values: `{', '.join(f'{float(dt):.6g}' for dt in summary['dt_values'])}`; "
            f"local cloud size: `{summary['particle_count']}` including the center."
        ),
        (
            f"Initial centers are sampled uniformly from the Double Gyre domain "
            f"with margin `{summary['center_margin']:.6g}`."
        ),
        (
            "Methods are chain-rule only: standard first-order LGR, polynomial "
            "coordinate regressions, and RBF GP. EDMD/K-composition is omitted."
        ),
        (
            f"Polynomial orders: `{config['polynomial_orders']}`; "
            f"baseline finite-difference step: `{config['baseline_radius']:.6g}`."
        ),
        "",
        "| dt | method | F error mean +/- std | relative F error mean +/- std | FTLE error mean +/- std | integrated normalized residual E_tilde(T) mean +/- std | time mean +/- std (s) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dt in summary["dt_values"]:
        dt_key = f"{float(dt):.12g}"
        for item in summary["estimators"]:
            key = str(item["key"])
            metrics = aggregate[dt_key][key]["metrics"]
            f_error = metrics["F_error_fro"]
            f_relative = metrics["F_relative_error"]
            ftle = metrics["ftle_error_abs"]
            residual = metrics["integrated_normalized_residual"]
            seconds = metrics["fit_seconds"]
            lines.append(
                f"| {float(dt):.6g} | {item['label']} | "
                f"{f_error['mean']:.6g} +/- {f_error['std']:.3g} | "
                f"{f_relative['mean']:.6g} +/- {f_relative['std']:.3g} | "
                f"{ftle['mean']:.6g} +/- {ftle['std']:.3g} | "
                f"{residual['mean']:.6g} +/- {residual['std']:.3g} | "
                f"{seconds['mean']:.6g} +/- {seconds['std']:.3g} |"
            )
    lines.extend(["", "Figures:"])
    for name, figure_path in summary["figures"].items():
        lines.append(f"- `{name}`: `{figure_path}`")
    lines.extend([
        "",
        "Data:",
        f"- `stats_csv`: `{summary['stats_csv']}`",
        f"- `aggregate_stats_csv`: `{summary['aggregate_stats_csv']}`",
        f"- `centers_csv`: `{summary['centers_csv']}`",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
