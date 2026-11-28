"""Run LGR evaluations from generated experiment datasets."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from lgr.array_api import (
    as_trajectory_data,
    compute_lcs_metrics,
    estimate_error,
    fit_deformation,
)
from lgr.experiments.artifacts import (
    ResultArtifact,
    load_dataset,
    load_json,
    save_results,
)
from lgr.experimental.regression import (
    ModelSelectionDeformationEstimator,
    PolynomialDeformationRegression,
    fit_anchored_gp_deformation,
    fit_library_deformation,
)
from lgr.experimental.bootstrap import BootstrapDeformationEstimator
from lgr.flows.abc_flow import ABCFlow
from lgr.flows.bickley_jet import BickleyJet
from lgr.flows.gyre import DoubleGyre
from lgr.regression.gaussian import GaussianKernelRegression
from lgr.regression.pseudoinverse import PseudoinverseRegression


def run_lgr_experiment_from_config(
    config: Mapping[str, Any] | str | Path,
    dataset: str | Path,
    output_dir: str | Path,
) -> ResultArtifact:
    """Run an array-core LGR experiment and save result artifacts."""

    cfg = load_json(config) if isinstance(config, str | Path) else dict(config)
    dataset_artifact = load_dataset(dataset)
    positions = dataset_artifact.arrays["positions"]
    times = dataset_artifact.arrays["times"]
    observed_mask = dataset_artifact.arrays.get("observed_mask")
    trajectories = as_trajectory_data(
        positions,
        times,
        observed_mask,
        metadata={"dataset_id": dataset_artifact.dataset_id},
    )
    backend = str(cfg.get("backend", cfg.get("lgr_backend", "numpy"))).lower()
    backend_options = dict(cfg.get("backend_options", {}))
    lgr_step_time = cfg.get("step_time", cfg.get("lgr_step_time"))
    lgr_step_stride = cfg.get("step_stride", cfg.get("lgr_step_stride"))
    regression_config = dict(cfg.get("regression", {}))

    start = time.perf_counter()
    deformation, library_deformation = _fit_experiment_deformation(
        trajectories,
        cfg,
        backend,
        backend_options,
        regression_config=regression_config,
        step_time=float(lgr_step_time) if lgr_step_time is not None else None,
        step_stride=int(lgr_step_stride) if lgr_step_stride is not None else None,
    )
    deformation_seconds = time.perf_counter() - start

    metric_names = _normalize_metric_names(cfg.get("metrics", ["ftle", "cauchy_green"]))
    finite_window = _finite_time_window(cfg, times)
    finite_deformation = None
    finite_library_deformation = None
    finite_errors = None

    start = time.perf_counter()
    metrics = compute_lcs_metrics(
        deformation,
        metrics=sorted(metric_names & {"ftle", "cauchy_green"}),
        backend=backend,
        backend_options=backend_options,
    )
    vorticity = None
    vorticity_valid = None
    vorticity_source = None
    if metric_names & {"vort", "vorticity", "lavd"}:
        vorticity, vorticity_valid, vorticity_source = _compute_vorticity(
            dataset_artifact,
            deformation,
            cfg,
        )
    lavd = (
        _compute_lavd(vorticity, vorticity_valid, deformation.dt, finite_window)
        if "lavd" in metric_names and vorticity is not None and vorticity_valid is not None
        else None
    )
    if finite_window is not None and metric_names & {"ftle", "cauchy_green"}:
        finite_deformation, finite_library_deformation = _fit_experiment_deformation(
            trajectories,
            cfg,
            backend,
            backend_options,
            regression_config=regression_config,
            start_index=finite_window[0],
            end_index=finite_window[1],
        )
        finite_metrics = compute_lcs_metrics(
            finite_deformation,
            metrics=sorted(metric_names & {"ftle", "cauchy_green"}),
            backend=backend,
            backend_options=backend_options,
        )
        finite_cfg = dict(cfg.get("finite_time", {}))
        if finite_cfg.get("metric_mode", "compose") == "compose":
            composed_metrics = _compute_composed_metrics(deformation, finite_window)
            if composed_metrics is not None:
                finite_metrics = MetricReplacement(
                    finite_metrics,
                    ftle=composed_metrics.get("ftle"),
                    cauchy_green=composed_metrics.get("cauchy_green"),
                )
        if finite_metrics.ftle is not None:
            metrics = MetricReplacement(metrics, ftle=finite_metrics.ftle)
        if finite_metrics.cauchy_green is not None:
            metrics = MetricReplacement(metrics, cauchy_green=finite_metrics.cauchy_green)
    metric_seconds = time.perf_counter() - start

    start = time.perf_counter()
    errors = (
        library_deformation.to_error_result()
        if library_deformation is not None
        else estimate_error(deformation, backend=backend, backend_options=backend_options)
    )
    if finite_window is not None:
        if finite_deformation is None:
            finite_deformation, finite_library_deformation = _fit_experiment_deformation(
                trajectories,
                cfg,
                backend,
                backend_options,
                regression_config=regression_config,
                start_index=finite_window[0],
                end_index=finite_window[1],
            )
        finite_errors = (
            finite_library_deformation.to_error_result()
            if finite_library_deformation is not None
            else estimate_error(
                finite_deformation,
                backend=backend,
                backend_options=backend_options,
            )
        )
    error_seconds = time.perf_counter() - start

    arrays = {
        "F": deformation.F,
        "valid": deformation.valid,
        "dt": deformation.dt,
        "neighbor_indices": deformation.neighbor_indices,
        "neighbor_mask": deformation.neighbor_mask,
        "rms_residual": errors.rms_residual,
        "normalized_residual": errors.normalized_residual,
    }
    if library_deformation is not None:
        arrays["coefficients"] = library_deformation.coefficients
        arrays["condition_number"] = library_deformation.condition_number
        arrays["length_scale"] = library_deformation.length_scale
        if library_deformation.prediction_variance is not None:
            arrays["prediction_variance"] = library_deformation.prediction_variance
            arrays["prediction_uncertainty"] = _prediction_uncertainty(
                library_deformation.prediction_variance
            )
        if library_deformation.F_variance is not None:
            arrays["F_variance"] = library_deformation.F_variance
            arrays["F_uncertainty"] = _tensor_uncertainty(
                library_deformation.F_variance
            )
        if library_deformation.hessian is not None:
            arrays["hessian"] = library_deformation.hessian
        if library_deformation.hessian_variance is not None:
            arrays["hessian_variance"] = library_deformation.hessian_variance
            arrays["hessian_uncertainty"] = _tensor_uncertainty(
                library_deformation.hessian_variance
            )
    if finite_deformation is not None:
        arrays["integrated_F"] = finite_deformation.F
        arrays["integrated_valid"] = finite_deformation.valid
        arrays["integrated_dt"] = finite_deformation.dt
    if finite_library_deformation is not None:
        arrays["integrated_coefficients"] = finite_library_deformation.coefficients
        arrays["integrated_condition_number"] = finite_library_deformation.condition_number
        arrays["integrated_length_scale"] = finite_library_deformation.length_scale
        if finite_library_deformation.prediction_variance is not None:
            arrays["integrated_prediction_variance"] = (
                finite_library_deformation.prediction_variance
            )
            arrays["integrated_prediction_uncertainty"] = _prediction_uncertainty(
                finite_library_deformation.prediction_variance
            )
        if finite_library_deformation.F_variance is not None:
            arrays["integrated_F_variance"] = finite_library_deformation.F_variance
            arrays["integrated_F_uncertainty"] = _tensor_uncertainty(
                finite_library_deformation.F_variance
            )
        if finite_library_deformation.hessian is not None:
            arrays["integrated_hessian"] = finite_library_deformation.hessian
        if finite_library_deformation.hessian_variance is not None:
            arrays["integrated_hessian_variance"] = (
                finite_library_deformation.hessian_variance
            )
            arrays["integrated_hessian_uncertainty"] = _tensor_uncertainty(
                finite_library_deformation.hessian_variance
            )
    if finite_errors is not None:
        arrays["integrated_rms_residual"] = finite_errors.rms_residual
        arrays["integrated_normalized_residual"] = finite_errors.normalized_residual
    if metrics.cauchy_green is not None:
        arrays["cauchy_green"] = metrics.cauchy_green
    if metrics.ftle is not None:
        arrays["ftle"] = metrics.ftle
    if vorticity is not None:
        arrays["vorticity"] = vorticity
    if lavd is not None:
        arrays["lavd"] = lavd

    result_id = str(
        cfg.get(
            "result_id",
            f"{dataset_artifact.dataset_id}_{cfg.get('name', 'lgr')}",
        )
    )
    metadata = {
        "artifact_type": "result",
        "dataset_id": dataset_artifact.dataset_id,
        "dataset_npz_path": str(dataset_artifact.npz_path),
        "model_config": cfg,
        "backend": backend,
        "lgr_step": {
            "step_time": float(deformation.dt[0]) if deformation.dt.size else float("nan"),
            "step_stride": (
                int(deformation.time_indices[0][1] - deformation.time_indices[0][0])
                if deformation.time_indices
                else 0
            ),
            "interval_count": len(deformation.time_indices),
        },
        "coverage": {
            "deformation_valid_fraction": _fraction_true(deformation.valid),
            "metric_valid_fraction": _fraction_true(metrics.valid),
            "error_valid_fraction": _fraction_true(errors.valid),
            "integrated_deformation_valid_fraction": (
                _fraction_true(finite_deformation.valid)
                if finite_deformation is not None
                else float("nan")
            ),
            "integrated_error_valid_fraction": (
                _fraction_true(finite_errors.valid)
                if finite_errors is not None
                else float("nan")
            ),
        },
        "residual": {
            "rms_mean": _nanmean(errors.rms_residual),
            "rms_median": _nanmedian(errors.rms_residual),
            "normalized_mean": _nanmean(errors.normalized_residual),
            "integrated_rms_mean": (
                _nanmean(finite_errors.rms_residual)
                if finite_errors is not None
                else float("nan")
            ),
            "integrated_normalized_mean": (
                _nanmean(finite_errors.normalized_residual)
                if finite_errors is not None
                else float("nan")
            ),
        },
        "runtime_seconds": {
            "deformation": deformation_seconds,
            "metrics": metric_seconds,
            "errors": error_seconds,
            "total": deformation_seconds + metric_seconds + error_seconds,
        },
    }
    if library_deformation is not None:
        experimental_metadata = {
            "name": regression_config.get("name"),
            "basis": library_deformation.basis_name,
            "basis_terms": library_deformation.basis_terms,
            "term_count": len(library_deformation.basis_terms),
            "length_scale": regression_config.get("length_scale", "rms"),
            "regularization": regression_config.get("regularization", 0.0),
        }
        if "kernel_length_scale" in dict(library_deformation.metadata):
            experimental_metadata["kernel"] = library_deformation.metadata.get("kernel")
            experimental_metadata["kernel_length_scale"] = (
                library_deformation.metadata.get("kernel_length_scale")
            )
            experimental_metadata["signal_variance"] = (
                library_deformation.metadata.get("signal_variance")
            )
            experimental_metadata["posterior_noise_variance"] = (
                library_deformation.metadata.get("posterior_noise_variance")
            )
            experimental_metadata["uncertainty"] = (
                library_deformation.metadata.get("uncertainty")
            )
        metadata["experimental_regression"] = experimental_metadata
        if _is_library_regression_config(regression_config):
            metadata["library_regression"] = experimental_metadata
    if finite_window is not None:
        i0, i1 = finite_window
        metadata["finite_time"] = {
            "start_index": int(i0),
            "end_index": int(i1),
            "start_time": float(times[i0]),
            "end_time": float(times[i1]),
            "duration": float(times[i1] - times[i0]),
        }
    if metrics.ftle is not None:
        metadata["ftle"] = {
            "finite_fraction": _fraction_finite(metrics.ftle),
            "min": _nanmin(metrics.ftle),
            "max": _nanmax(metrics.ftle),
        }
    if vorticity_source is not None:
        metadata["vorticity"] = {
            "source": vorticity_source,
            "finite_fraction": _fraction_finite(vorticity),
            "min": _nanmin(vorticity),
            "max": _nanmax(vorticity),
        }
    if lavd is not None:
        metadata["lavd"] = {
            "finite_fraction": _fraction_finite(lavd),
            "min": _nanmin(lavd),
            "max": _nanmax(lavd),
        }

    return save_results(output_dir, result_id, arrays, metadata)


class MetricReplacement:
    """Small compatibility wrapper for replacing selected metric arrays."""

    def __init__(self, original, *, ftle=None, cauchy_green=None):
        self.valid = original.valid
        self.cauchy_green = original.cauchy_green if cauchy_green is None else cauchy_green
        self.ftle = original.ftle if ftle is None else ftle
        self.metadata = original.metadata


def _fit_experiment_deformation(
    trajectories,
    cfg: Mapping[str, Any],
    backend: str,
    backend_options: Mapping[str, Any],
    *,
    regression_config: Mapping[str, Any],
    start_index: int | None = None,
    end_index: int | None = None,
    step_time: float | None = None,
    step_stride: int | None = None,
):
    # `_finite_time_window` resolves the configured times to row indices, so
    # this helper is index-addressed throughout. It used to forward them as
    # `start_time`/`end_time` and lean on those parameters silently treating an
    # `int` as an index -- the overload that made `end_time=5` and
    # `end_time=5.0` select different windows.
    if _is_library_regression_config(regression_config):
        regularization = regression_config.get("regularization", 0.0)
        library = fit_library_deformation(
            trajectories,
            start_index=start_index,
            end_index=end_index,
            step_time=step_time,
            step_stride=step_stride,
            k_neighbors=cfg.get("k_neighbors"),
            order=int(regression_config.get("order", 1)),
            regularization=0.0 if regularization is None else float(regularization),
            length_scale=regression_config.get("length_scale", "rms"),
            include_intercept=bool(regression_config.get("include_intercept", False)),
            condition_threshold=float(
                regression_config.get("condition_threshold", 1.0e12)
            ),
            keep_residual_vectors=bool(
                regression_config.get("keep_residual_vectors", False)
            ),
            backend=backend,
        )
        return library.to_deformation_result(), library
    if _is_anchored_gp_regression_config(regression_config):
        regularization = regression_config.get("regularization", 1.0e-8)
        kernel_length_scale = _gp_kernel_length_scale_from_config(regression_config)
        coordinate_length_scale = _coordinate_length_scale_from_config(regression_config)
        gp_result = fit_anchored_gp_deformation(
            trajectories,
            start_index=start_index,
            end_index=end_index,
            step_time=step_time,
            step_stride=step_stride,
            k_neighbors=cfg.get("k_neighbors"),
            kernel_length_scale=kernel_length_scale,
            regularization=0.0 if regularization is None else float(regularization),
            signal_variance=float(regression_config.get("signal_variance", 1.0)),
            length_scale=coordinate_length_scale,
            condition_threshold=float(
                regression_config.get("condition_threshold", 1.0e12)
            ),
            compute_hessian=bool(regression_config.get("compute_hessian", True)),
            keep_residual_vectors=bool(
                regression_config.get("keep_residual_vectors", False)
            ),
            backend=backend,
        )
        return gp_result.to_deformation_result(), gp_result

    deformation = fit_deformation(
        trajectories,
        start_index=start_index,
        end_index=end_index,
        step_time=step_time,
        step_stride=step_stride,
        k_neighbors=cfg.get("k_neighbors"),
        backend=backend,
        backend_options=backend_options,
        regression=_regression_from_config(regression_config),
    )
    return deformation, None


def _is_library_regression_config(config: Mapping[str, Any]) -> bool:
    return str(config.get("name", "pseudoinverse")).lower() in {
        "polynomial_library",
        "library_polynomial",
    }


def _is_anchored_gp_regression_config(config: Mapping[str, Any]) -> bool:
    return str(config.get("name", "pseudoinverse")).lower() in {
        "anchored_gp",
        "anchored_rbf_gp",
        "gp_library",
        "rkhs_gp",
    }


def _gp_kernel_length_scale_from_config(config: Mapping[str, Any]) -> float:
    if "kernel_length_scale" in config:
        return float(config["kernel_length_scale"])
    if "sigma" in config:
        return float(config["sigma"])
    length_scale = config.get("length_scale")
    if isinstance(length_scale, (int, float)):
        return float(length_scale)
    return 1.0


def _coordinate_length_scale_from_config(config: Mapping[str, Any]) -> str | float:
    if "length_scale_mode" in config:
        return config["length_scale_mode"]
    if "coordinate_length_scale" in config:
        return config["coordinate_length_scale"]
    length_scale = config.get("length_scale")
    if isinstance(length_scale, str):
        return length_scale
    return "rms"


def _normalize_metric_names(metrics: Any) -> set[str]:
    names = {"ftle", "cauchy_green"} if metrics == "all" else set(metrics)
    if "vorticity" in names:
        names.add("vort")
    unknown = names - {"ftle", "cauchy_green", "lavd", "vort", "vorticity"}
    if unknown:
        raise ValueError(f"unsupported experiment metric(s): {sorted(unknown)}")
    return names


def _finite_time_window(cfg: Mapping[str, Any], times: np.ndarray) -> tuple[int, int] | None:
    finite_cfg = dict(cfg.get("finite_time", {}))
    start_time = float(finite_cfg.get("start_time", cfg.get("start_time", times[0])))
    end_time = finite_cfg.get("end_time", cfg.get("end_time"))
    duration = finite_cfg.get(
        "duration",
        cfg.get("finite_time_horizon", cfg.get("analysis_horizon")),
    )
    if end_time is None and duration is None:
        return None
    if end_time is None:
        end_time = start_time + float(duration)
    end_time = min(float(end_time), float(times[-1]))
    i0 = _nearest_time_index(times, start_time)
    i1 = _nearest_time_index(times, end_time)
    if i1 <= i0:
        raise ValueError("finite-time analysis window must contain at least one interval")
    return i0, i1


def _nearest_time_index(times: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(times - value)))


def _compute_vorticity(
    dataset_artifact,
    deformation,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, str]:
    source = str(cfg.get("vorticity_source", "analytic_if_available"))
    if source in {"analytic", "analytic_if_available"}:
        analytic = _compute_analytic_vorticity(dataset_artifact, deformation.time_indices)
        if analytic is not None:
            return (*analytic, "analytic")
        if source == "analytic":
            raise ValueError(
                f"analytic vorticity is not available for dataset case "
                f"{dataset_artifact.metadata.get('case')!r}"
            )
    return (
        _compute_vorticity_from_deformation(deformation),
        deformation.valid,
        "lgr_deformation",
    )


def _compute_vorticity_from_deformation(deformation) -> np.ndarray:
    F = deformation.F
    n_particles, n_intervals, dim, _ = F.shape
    eye = np.eye(dim)[None, None, :, :]
    dt = deformation.dt[None, :, None, None]
    L = (F - eye) / dt
    valid = deformation.valid & np.all(np.isfinite(L), axis=(-2, -1))

    if dim == 2:
        vort = L[:, :, 1, 0] - L[:, :, 0, 1]
        vort[~valid] = np.nan
        return vort
    if dim == 3:
        vort = np.empty((n_particles, n_intervals, 3), dtype=float)
        vort[:, :, 0] = L[:, :, 2, 1] - L[:, :, 1, 2]
        vort[:, :, 1] = L[:, :, 0, 2] - L[:, :, 2, 0]
        vort[:, :, 2] = L[:, :, 1, 0] - L[:, :, 0, 1]
        vort[~valid] = np.nan
        return vort

    n_comp = dim * (dim - 1) // 2
    vort = np.full((n_particles, n_intervals, n_comp), np.nan, dtype=float)
    comp = 0
    for ii in range(dim - 1, -1, -1):
        for jj in range(dim - 1, -1, -1):
            if jj < ii:
                vort[:, :, comp] = L[:, :, ii, jj] - L[:, :, jj, ii]
                comp += 1
    vort[~valid] = np.nan
    return vort


def _compute_analytic_vorticity(
    dataset_artifact,
    time_indices: tuple[tuple[int, int], ...] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    case = str(dataset_artifact.metadata.get("case", ""))
    positions = dataset_artifact.arrays["positions"]
    times = dataset_artifact.arrays["times"]
    observed = dataset_artifact.arrays.get("observed_mask")
    if observed is None:
        observed = np.all(np.isfinite(positions), axis=2)
    if case == "double_gyre":
        flow = DoubleGyre(parameters=dataset_artifact.metadata.get("flow_parameters"))
    elif case == "bickley_jet":
        flow = BickleyJet(
            parameters=dataset_artifact.metadata.get("flow_parameters"),
            nondimensional=True,
        )
    elif case == "abc_flow":
        flow = ABCFlow(parameters=dataset_artifact.metadata.get("flow_parameters"))
    else:
        return None

    n_particles, n_times, dim = positions.shape
    intervals = time_indices or tuple((idx, idx + 1) for idx in range(n_times - 1))
    if dim == 2:
        vort = np.full((n_particles, len(intervals)), np.nan, dtype=float)
    else:
        vort = np.full((n_particles, len(intervals), 3), np.nan, dtype=float)
    valid = np.zeros((n_particles, len(intervals)), dtype=bool)

    for idx, (idx0, idx1) in enumerate(intervals):
        t = times[idx0]
        valid[:, idx] = observed[:, idx0] & observed[:, idx1]
        finite = valid[:, idx] & np.all(np.isfinite(positions[:, idx0, :]), axis=1)
        if not np.any(finite):
            continue
        if case == "abc_flow":
            grad = _abc_gradient_batch(flow, positions[finite, idx0, :])
        else:
            grad_raw = np.asarray(flow.gradient(positions[finite, idx0, :].T, float(t)))
            if grad_raw.ndim == 2:
                grad = grad_raw[None, :, :]
            else:
                grad = np.moveaxis(grad_raw, -1, 0)
        vort[finite, idx] = _vorticity_from_gradient_batch(grad)
    valid &= np.all(np.isfinite(vort), axis=2) if vort.ndim == 3 else np.isfinite(vort)
    return vort, valid


def _compute_composed_metrics(deformation, window: tuple[int, int]) -> dict[str, np.ndarray] | None:
    idx0, idx1 = window
    interval_lookup = {
        pair: interval_idx for interval_idx, pair in enumerate(deformation.time_indices)
    }
    if not deformation.time_indices:
        return None
    stride = deformation.time_indices[0][1] - deformation.time_indices[0][0]
    if stride <= 0:
        return None

    cursor = idx0
    interval_ids: list[int] = []
    while cursor < idx1:
        nxt = min(cursor + stride, idx1)
        interval_id = interval_lookup.get((cursor, nxt))
        if interval_id is None:
            return None
        interval_ids.append(interval_id)
        cursor = nxt
    if not interval_ids:
        return None

    F_total = np.broadcast_to(
        np.eye(deformation.F.shape[2]),
        (deformation.F.shape[0], deformation.F.shape[2], deformation.F.shape[3]),
    ).copy()
    valid = np.ones(deformation.F.shape[0], dtype=bool)
    for interval_id in interval_ids:
        F_step = deformation.F[:, interval_id]
        valid &= deformation.valid[:, interval_id] & np.all(np.isfinite(F_step), axis=(1, 2))
        F_total = F_step @ F_total
    F_total[~valid] = np.nan
    C = np.swapaxes(F_total, -1, -2) @ F_total
    C[~valid] = np.nan
    lam = np.full(valid.shape, np.nan, dtype=float)
    if np.any(valid):
        lam[valid] = np.linalg.eigvalsh(C[valid])[:, -1]
    duration = float(deformation.trajectory.times[idx1] - deformation.trajectory.times[idx0])
    ftle = np.full((valid.shape[0], 1), np.nan, dtype=float)
    ok = valid & np.isfinite(lam) & (lam > 0.0) & (duration > 0.0)
    ftle[ok, 0] = np.log(lam[ok]) / (2.0 * duration)
    return {"cauchy_green": C[:, None], "ftle": ftle}


def _abc_gradient_batch(flow: ABCFlow, positions: np.ndarray) -> np.ndarray:
    x = positions[:, 0]
    y = positions[:, 1]
    z = positions[:, 2]
    A = float(flow.parameters["A"])
    B = float(flow.parameters["B"])
    C = float(flow.parameters["C"])
    grad = np.empty((positions.shape[0], 3, 3), dtype=float)
    grad[:, 0, 0] = 0.0
    grad[:, 0, 1] = -C * np.sin(y)
    grad[:, 0, 2] = A * np.cos(z)
    grad[:, 1, 0] = B * np.cos(x)
    grad[:, 1, 1] = 0.0
    grad[:, 1, 2] = -A * np.sin(z)
    grad[:, 2, 0] = -B * np.sin(x)
    grad[:, 2, 1] = C * np.cos(y)
    grad[:, 2, 2] = 0.0
    return grad


def _vorticity_from_gradient_batch(grad: np.ndarray) -> np.ndarray:
    dim = grad.shape[1]
    if dim == 2:
        return grad[:, 1, 0] - grad[:, 0, 1]
    if dim == 3:
        return np.column_stack([
            grad[:, 2, 1] - grad[:, 1, 2],
            grad[:, 0, 2] - grad[:, 2, 0],
            grad[:, 1, 0] - grad[:, 0, 1],
        ])
    raise ValueError(f"unsupported vorticity dimension: {dim}")


def _compute_lavd(
    vorticity: np.ndarray,
    valid: np.ndarray,
    dt: np.ndarray,
    window: tuple[int, int] | None,
) -> np.ndarray:
    start, end = window if window is not None else (0, valid.shape[1])
    if end <= start:
        return np.full((valid.shape[0], 1), np.nan)

    vort = vorticity[:, :, None] if vorticity.ndim == 2 else vorticity
    valid_window = valid[:, start:end] & np.all(
        np.isfinite(vort[:, start:end, :]),
        axis=2,
    )
    valid_particles = np.all(valid_window, axis=1)
    lavd = np.full(valid.shape[0], np.nan, dtype=float)
    accum = np.zeros(np.sum(valid_particles), dtype=float)
    if accum.size == 0:
        return lavd[:, None]

    for interval_idx in range(start, end):
        vort_step = vort[valid_particles, interval_idx, :]
        mean_vort = np.mean(vort_step, axis=0, keepdims=True)
        deviation = vort_step - mean_vort
        accum += np.linalg.norm(deviation, axis=1) * abs(float(dt[interval_idx]))

    lavd[valid_particles] = accum
    return lavd[:, None]


def _regression_from_config(config: Mapping[str, Any]) -> object:
    name = str(config.get("name", "pseudoinverse")).lower()
    regularization = config.get("regularization")
    if name == "pseudoinverse":
        return PseudoinverseRegression(regularization=regularization)
    if name == "gaussian":
        return GaussianKernelRegression(
            sigma=config.get("sigma"),
            regularization=regularization,
        )
    if name in {"polynomial", "polynomial_deformation"}:
        return PolynomialDeformationRegression(
            order=int(config.get("order", 2)),
            regularization=regularization if regularization is not None else 0.0,
            include_intercept=bool(config.get("include_intercept", False)),
            length_scale=config.get("length_scale", "rms"),
            condition_threshold=float(config.get("condition_threshold", 1.0e12)),
        )
    if name in {"bootstrap", "bootstrap_deformation"}:
        base_cfg = dict(config.get("base_regression", {"name": "pseudoinverse"}))
        base = _regression_from_config(base_cfg)
        return BootstrapDeformationEstimator(
            estimator=base,
            n_samples=int(config.get("n_samples", 64)),
            sample_size=config.get("sample_size", 0.75),
            random_state=config.get("random_state", config.get("seed")),
            confidence=float(config.get("confidence", 0.95)),
            condition_threshold=float(config.get("condition_threshold", 1.0e12)),
            min_valid_samples=int(config.get("min_valid_samples", 8)),
        )
    if name in {"model_selection", "select_model", "model_selection_deformation"}:
        return ModelSelectionDeformationEstimator(
            candidate_models=tuple(config.get(
                "candidate_models",
                (
                    "first_order",
                    "polynomial_order_2",
                    "polynomial_order_4",
                    "anchored_gp",
                ),
            )),
            validation_fraction=float(config.get("validation_fraction", 0.25)),
            min_improvement=float(config.get("min_improvement", 0.05)),
            regularization=regularization if regularization is not None else 0.0,
            length_scale=config.get("length_scale", "rms"),
            condition_threshold=float(config.get("condition_threshold", 1.0e12)),
            kernel_length_scale=float(config.get("kernel_length_scale", 1.0)),
            gp_regularization=config.get("gp_regularization", 1.0e-8),
            signal_variance=float(config.get("signal_variance", 1.0)),
            random_state=config.get("random_state", config.get("seed", 0)),
        )
    raise ValueError(f"unsupported regression: {name!r}")


def _fraction_true(mask: np.ndarray) -> float:
    if mask.size == 0:
        return 0.0
    return float(np.mean(mask.astype(float)))


def _fraction_finite(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(np.isfinite(values)))


def _prediction_uncertainty(variance: np.ndarray) -> np.ndarray:
    values = np.asarray(variance, dtype=float)
    finite = np.isfinite(values) & (values >= 0.0)
    count = np.sum(finite, axis=-1)
    total = np.sum(np.where(finite, values, 0.0), axis=-1)
    uncertainty = np.full(values.shape[:-1], np.nan, dtype=float)
    valid = count > 0
    uncertainty[valid] = np.sqrt(total[valid] / count[valid])
    return uncertainty


def _tensor_uncertainty(variance: np.ndarray) -> np.ndarray:
    values = np.asarray(variance, dtype=float)
    finite = np.isfinite(values) & (values >= 0.0)
    axes = tuple(range(2, values.ndim))
    total = np.sum(np.where(finite, values, 0.0), axis=axes)
    count = np.sum(finite, axis=axes)
    uncertainty = np.full(values.shape[:2], np.nan, dtype=float)
    valid = count > 0
    uncertainty[valid] = np.sqrt(total[valid])
    return uncertainty


def _nanmean(values: np.ndarray | None) -> float:
    if values is None or not np.any(np.isfinite(values)):
        return float("nan")
    return float(np.nanmean(values))


def _nanmedian(values: np.ndarray | None) -> float:
    if values is None or not np.any(np.isfinite(values)):
        return float("nan")
    return float(np.nanmedian(values))


def _nanmin(values: np.ndarray) -> float:
    if not np.any(np.isfinite(values)):
        return float("nan")
    return float(np.nanmin(values))


def _nanmax(values: np.ndarray) -> float:
    if not np.any(np.isfinite(values)):
        return float("nan")
    return float(np.nanmax(values))
