"""Publication-style figure generation for LGR experiment artifacts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lgr-matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Colormap
from scipy.interpolate import griddata

from lgr.experiments.artifacts import (
    ResultArtifact,
    load_dataset,
    load_json,
    load_results,
    save_json,
)


def make_figures_from_config(
    config: Mapping[str, Any] | str | Path,
    results: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Generate static PNG/PDF figures for an experiment result artifact."""

    cfg = load_json(config) if isinstance(config, str | Path) else dict(config)
    result = load_results(results)
    dataset_path = cfg.get("dataset") or result.metadata.get("dataset_npz_path")
    if dataset_path is None:
        raise ValueError("figure config or result metadata must provide a dataset path")
    dataset = load_dataset(dataset_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    outputs = tuple(cfg.get(
        "outputs",
        [
            "trajectory_layout",
            "ftle",
            "lavd",
            "vorticity",
            "one_snapshot_residual",
            "integrated_residual",
        ],
    ))

    figure_paths: list[str] = []
    if "trajectory_layout" in outputs:
        figure_paths.extend(_save_trajectory_layout(
            dataset.arrays,
            result,
            output,
            result.result_id,
        ))
    if "lpt_coverage" in outputs or "observation_coverage" in outputs:
        figure_paths.extend(_save_lpt_coverage(
            dataset.arrays,
            output,
            result.result_id,
        ))
    if "ftle" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="ftle",
            label="FTLE",
            stem_suffix="ftle",
            position_index=_finite_start_index(result),
        ))
    if "lavd" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="lavd",
            label="LAVD",
            stem_suffix="lavd",
            position_index=_finite_start_index(result),
        ))
    if "vorticity" in outputs or "vort" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="vorticity",
            label="Vorticity",
            stem_suffix="vorticity",
            symmetric=True,
        ))
    if "one_snapshot_residual" in outputs or "residual_map" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="rms_residual",
            label="1-snapshot RMS residual",
            stem_suffix="one_snapshot_residual",
        ))
    if "integrated_residual" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="integrated_rms_residual",
            label="Integrated RMS residual",
            stem_suffix="integrated_residual",
            position_index=_finite_start_index(result),
        ))
    if "normalized_residual" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="normalized_residual",
            label="Normalized residual",
            stem_suffix="normalized_residual",
        ))
    if "condition_number" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="condition_number",
            label="log10 condition number",
            stem_suffix="condition_number",
            value_transform=_finite_log10,
        ))
    if "length_scale" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="length_scale",
            label="Length scale",
            stem_suffix="length_scale",
        ))
    if "prediction_uncertainty" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="prediction_uncertainty",
            label="GP prediction uncertainty",
            stem_suffix="prediction_uncertainty",
        ))
    if "F_uncertainty" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="F_uncertainty",
            label="GP deformation-gradient uncertainty",
            stem_suffix="F_uncertainty",
        ))
    if "hessian_uncertainty" in outputs:
        figure_paths.extend(_save_scalar_figure(
            dataset.arrays,
            result,
            output,
            key="hessian_uncertainty",
            label="GP Hessian uncertainty",
            stem_suffix="hessian_uncertainty",
        ))
    if "residual_histogram" in outputs:
        figure_paths.extend(_save_residual_figure(result, output))

    summary = {
        "result_id": result.result_id,
        "dataset_id": dataset.dataset_id,
        "figures": figure_paths,
        "format": ["png", "pdf"],
    }
    save_json(output / "figure_summary.json", summary)
    return summary


def _save_trajectory_layout(
    arrays: Mapping[str, np.ndarray],
    result: ResultArtifact,
    output: Path,
    prefix: str,
) -> list[str]:
    positions = arrays["positions"]
    dim = positions.shape[2]
    initial = positions[:, 0, :]
    final = positions[:, -1, :]
    predicted = _predict_final_positions(arrays, result)
    predicted_finite = (
        np.all(np.isfinite(predicted), axis=1) if predicted is not None else None
    )

    fig = plt.figure(figsize=(8, 4.2))
    if dim == 3:
        ax0 = fig.add_subplot(1, 2, 1, projection="3d")
        ax1 = fig.add_subplot(1, 2, 2, projection="3d")
        ax0.scatter(initial[:, 0], initial[:, 1], initial[:, 2], s=10)
        ax1.scatter(final[:, 0], final[:, 1], final[:, 2], s=10, label="observed")
        if predicted is not None and np.any(predicted_finite):
            pred = predicted[predicted_finite]
            ax1.scatter(
                pred[:, 0],
                pred[:, 1],
                pred[:, 2],
                c="red",
                marker="x",
                s=18,
                linewidths=0.8,
                label="predicted",
            )
            ax1.legend(loc="best", fontsize=8)
        for ax, title in [(ax0, "initial"), (ax1, "final")]:
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("z")
    else:
        ax0 = fig.add_subplot(1, 2, 1)
        ax1 = fig.add_subplot(1, 2, 2)
        ax0.scatter(initial[:, 0], initial[:, 1], s=10)
        ax1.scatter(final[:, 0], final[:, 1], s=10, label="observed")
        if predicted is not None and np.any(predicted_finite):
            pred = predicted[predicted_finite]
            ax1.scatter(
                pred[:, 0],
                pred[:, 1],
                c="red",
                marker="x",
                s=18,
                linewidths=0.8,
                label="predicted",
            )
            ax1.legend(loc="best", fontsize=8)
        for ax, title in [(ax0, "initial"), (ax1, "final")]:
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal", adjustable="box")

    fig.suptitle("Trajectory layout")
    fig.tight_layout()
    return _save_both(fig, output / f"{prefix}_trajectory_layout")


def _save_lpt_coverage(
    arrays: Mapping[str, np.ndarray],
    output: Path,
    prefix: str,
) -> list[str]:
    observed = np.asarray(
        arrays.get(
            "observed_mask",
            np.all(np.isfinite(np.asarray(arrays["positions"], dtype=float)), axis=2),
        ),
        dtype=bool,
    )
    times = np.asarray(arrays.get("times", np.arange(observed.shape[1])), dtype=float)
    coverage = np.mean(observed, axis=0)

    fig, (ax0, ax1) = plt.subplots(
        2,
        1,
        figsize=(7.5, 4.6),
        sharex=True,
        gridspec_kw={"height_ratios": [2.5, 1.0]},
    )
    extent = [float(times[0]), float(times[-1]), observed.shape[0], 0]
    ax0.imshow(observed.astype(float), aspect="auto", interpolation="nearest", extent=extent)
    ax0.set_ylabel("particle")
    ax0.set_title("Observation mask")
    ax1.plot(times, coverage, color="black", linewidth=1.5)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("time")
    ax1.set_ylabel("coverage")
    fig.tight_layout()
    return _save_both(fig, output / f"{prefix}_lpt_coverage")


def _predict_final_positions(
    arrays: Mapping[str, np.ndarray],
    result: ResultArtifact,
) -> np.ndarray | None:
    required = {"coefficients", "length_scale", "neighbor_indices", "neighbor_mask", "valid"}
    if not required.issubset(result.arrays):
        return None

    positions = np.asarray(arrays["positions"], dtype=float)
    coefficients = np.asarray(result.arrays["coefficients"], dtype=float)
    length_scale = np.asarray(result.arrays["length_scale"], dtype=float)
    neighbor_indices = np.asarray(result.arrays["neighbor_indices"], dtype=int)
    neighbor_mask = np.asarray(result.arrays["neighbor_mask"], dtype=bool)
    valid = np.asarray(result.arrays["valid"], dtype=bool)

    if coefficients.ndim != 4 or neighbor_indices.ndim != 3:
        return None
    if valid.shape[:2] != coefficients.shape[:2]:
        return None

    interval_idx = _first_true_interval(valid)
    step_stride = int(result.metadata.get("lgr_step", {}).get("step_stride", 1))
    start_idx = interval_idx
    end_idx = min(start_idx + max(1, step_stride), positions.shape[1] - 1)
    if end_idx <= start_idx:
        return None

    basis_terms = _experimental_basis_terms(result)
    regression_name = _experimental_regression_name(result)
    n_particles, _, dim = positions.shape
    pos0 = positions[:, start_idx, :]
    pos1 = positions[:, end_idx, :]
    predicted_sum = np.zeros((n_particles, dim), dtype=float)
    predicted_count = np.zeros(n_particles, dtype=int)

    for particle_idx in range(n_particles):
        if not valid[particle_idx, interval_idx]:
            continue
        h = float(length_scale[particle_idx, interval_idx])
        if not np.isfinite(h) or h <= np.finfo(float).eps:
            continue
        good = neighbor_mask[particle_idx, interval_idx]
        neigh = neighbor_indices[particle_idx, interval_idx, good]
        neigh = neigh[(neigh >= 0) & (neigh < n_particles)]
        finite_neigh = (
            np.all(np.isfinite(pos0[neigh]), axis=1)
            & np.all(np.isfinite(pos1[neigh]), axis=1)
            if neigh.size
            else np.zeros(0, dtype=bool)
        )
        neigh = neigh[finite_neigh]
        if neigh.size == 0 or not np.all(np.isfinite(pos1[particle_idx])):
            continue

        x0_rel = pos0[neigh] - pos0[particle_idx]
        xi = x0_rel / h
        coeff = coefficients[particle_idx, interval_idx]
        if regression_name in {"anchored_gp", "anchored_rbf_gp", "gp_library", "rkhs_gp"}:
            rel_pred = _predict_anchored_gp_relative(result, xi, coeff)
        elif basis_terms:
            rel_pred = _predict_polynomial_relative(xi, coeff, basis_terms)
        else:
            rel_pred = None
        if rel_pred is None or rel_pred.shape != (neigh.size, dim):
            continue

        absolute_pred = pos1[particle_idx] + rel_pred
        finite_pred = np.all(np.isfinite(absolute_pred), axis=1)
        for target_idx, target_pred in zip(neigh[finite_pred], absolute_pred[finite_pred]):
            predicted_sum[target_idx] += target_pred
            predicted_count[target_idx] += 1

    predicted = np.full((n_particles, dim), np.nan, dtype=float)
    has_prediction = predicted_count > 0
    if not np.any(has_prediction):
        return None
    predicted[has_prediction] = (
        predicted_sum[has_prediction] / predicted_count[has_prediction][:, None]
    )
    return predicted


def _first_true_interval(valid: np.ndarray) -> int:
    valid_by_interval = np.any(valid, axis=0)
    if not np.any(valid_by_interval):
        return 0
    return int(np.where(valid_by_interval)[0][0])


def _experimental_basis_terms(result: ResultArtifact) -> tuple[tuple[int, ...], ...]:
    metadata = (
        result.metadata.get("experimental_regression")
        or result.metadata.get("library_regression")
        or {}
    )
    return tuple(tuple(int(value) for value in term) for term in metadata.get("basis_terms", ()))


def _experimental_regression_name(result: ResultArtifact) -> str:
    metadata = (
        result.metadata.get("experimental_regression")
        or result.metadata.get("library_regression")
        or result.metadata.get("model_config", {}).get("regression", {})
    )
    return str(metadata.get("name", "")).lower()


def _predict_polynomial_relative(
    xi: np.ndarray,
    coefficients: np.ndarray,
    basis_terms: tuple[tuple[int, ...], ...],
) -> np.ndarray | None:
    if coefficients.shape[1] < len(basis_terms):
        return None
    columns = [
        np.prod(xi ** np.asarray(term, dtype=int)[None, :], axis=1)
        for term in basis_terms
    ]
    design = np.column_stack(columns)
    return design @ coefficients[:, : len(basis_terms)].T


def _predict_anchored_gp_relative(
    result: ResultArtifact,
    xi: np.ndarray,
    coefficients: np.ndarray,
) -> np.ndarray | None:
    n_centers = xi.shape[0]
    if coefficients.shape[1] < n_centers:
        return None
    metadata = result.metadata.get("experimental_regression", {})
    kernel_length_scale = float(metadata.get("kernel_length_scale", 1.0))
    signal_variance = float(metadata.get("signal_variance", 1.0))
    K0 = _anchored_rbf_kernel(
        xi,
        xi,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    return K0 @ coefficients[:, :n_centers].T


def _anchored_rbf_kernel(
    x: np.ndarray,
    y: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    k_xy = _rbf_kernel(
        x,
        y,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    zero_x = np.zeros((1, x.shape[1]), dtype=float)
    zero_y = np.zeros((1, y.shape[1]), dtype=float)
    k_x0 = _rbf_kernel(
        x,
        zero_x,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    k_0y = _rbf_kernel(
        zero_y,
        y,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    return k_xy - k_x0 - k_0y + signal_variance


def _rbf_kernel(
    x: np.ndarray,
    y: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    sq_dist = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2)
    return signal_variance * np.exp(-sq_dist / (2.0 * kernel_length_scale**2))


def _save_scalar_figure(
    arrays: Mapping[str, np.ndarray],
    result: ResultArtifact,
    output: Path,
    *,
    key: str,
    label: str,
    stem_suffix: str,
    position_index: int | None = None,
    symmetric: bool = False,
    value_transform=None,
) -> list[str]:
    if key not in result.arrays:
        return []
    values_by_interval = result.arrays[key]
    if not np.any(np.isfinite(values_by_interval)):
        return []

    values_by_interval = _scalarize(values_by_interval)
    if value_transform is not None:
        values_by_interval = value_transform(values_by_interval)
    interval_idx = _first_finite_interval(values_by_interval)
    values = values_by_interval[:, interval_idx]
    pos_idx = interval_idx if position_index is None else position_index
    positions = arrays["positions"][:, pos_idx, :]
    dim = positions.shape[1]
    finite = np.isfinite(values) & np.all(np.isfinite(positions), axis=1)
    if not np.any(finite):
        return []

    fig = plt.figure(figsize=(7, 5))
    if dim == 2 and np.sum(finite) >= 4:
        ax = fig.add_subplot(1, 1, 1)
        artist = _render_2d_scalar(
            ax,
            positions[finite],
            values[finite],
            symmetric=symmetric,
        )
        cbar = fig.colorbar(artist, ax=ax, shrink=0.82)
        formatter = cbar.ax.yaxis.get_major_formatter()
        if hasattr(formatter, "set_useOffset"):
            formatter.set_useOffset(False)
        cbar.update_ticks()
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="box")
    elif dim == 3:
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        artist = ax.scatter(
            positions[finite, 0],
            positions[finite, 1],
            positions[finite, 2],
            c=values[finite],
            s=12,
            cmap="coolwarm" if symmetric else "inferno",
        )
        fig.colorbar(artist, ax=ax, shrink=0.82)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
    else:
        ax = fig.add_subplot(1, 1, 1)
        artist = ax.scatter(positions[finite, 0], values[finite], c=values[finite])
        fig.colorbar(artist, ax=ax, shrink=0.82)
        ax.set_xlabel("particle")

    fig.suptitle(label)
    fig.tight_layout()
    return _save_both(fig, output / f"{result.result_id}_{stem_suffix}")


def _save_residual_figure(result: ResultArtifact, output: Path) -> list[str]:
    residual = result.arrays.get("rms_residual")
    if residual is None or not np.any(np.isfinite(residual)):
        return []
    values = residual[np.isfinite(residual)]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(values, bins=min(30, max(5, values.size // 2)), color="#4c72b0", alpha=0.9)
    ax.set_xlabel("RMS residual")
    ax.set_ylabel("count")
    ax.set_title("Residual distribution")
    fig.tight_layout()
    return _save_both(fig, output / f"{result.result_id}_residual_hist")


def _scalarize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim == 2:
        return arr
    return np.linalg.norm(arr, axis=-1)


def _first_finite_interval(values: np.ndarray) -> int:
    finite_by_interval = np.any(np.isfinite(values), axis=0)
    if not np.any(finite_by_interval):
        return 0
    return int(np.where(finite_by_interval)[0][0])


def _finite_log10(values: np.ndarray) -> np.ndarray:
    transformed = np.full_like(values, np.nan, dtype=float)
    finite = np.isfinite(values) & (values > 0)
    transformed[finite] = np.log10(values[finite])
    return transformed


def _finite_start_index(result: ResultArtifact) -> int:
    return int(result.metadata.get("finite_time", {}).get("start_index", 0))


def _render_2d_scalar(
    ax,
    positions: np.ndarray,
    values: np.ndarray,
    *,
    symmetric: bool = False,
):
    cmap = _scalar_cmap("coolwarm" if symmetric else "inferno")
    vmin, vmax = _robust_limits(values, symmetric=symmetric)
    structured = _structured_grid(positions, values)
    if structured is not None:
        x_unique, y_unique, field = structured
        return ax.pcolormesh(
            x_unique,
            y_unique,
            np.ma.masked_invalid(np.clip(field, vmin, vmax)),
            shading="gouraud",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )

    if positions.shape[0] < 8:
        return ax.scatter(
            positions[:, 0],
            positions[:, 1],
            c=np.clip(values, vmin, vmax),
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            s=18,
        )

    x_min, x_max = float(np.nanmin(positions[:, 0])), float(np.nanmax(positions[:, 0]))
    y_min, y_max = float(np.nanmin(positions[:, 1])), float(np.nanmax(positions[:, 1]))
    if x_min == x_max or y_min == y_max:
        return ax.scatter(
            positions[:, 0],
            positions[:, 1],
            c=np.clip(values, vmin, vmax),
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            s=18,
        )

    nx, ny = _field_resolution(x_min, x_max, y_min, y_max)
    gx = np.linspace(x_min, x_max, nx)
    gy = np.linspace(y_min, y_max, ny)
    grid_x, grid_y = np.meshgrid(gx, gy)

    try:
        field = griddata(positions, values, (grid_x, grid_y), method="cubic")
    except Exception:
        field = griddata(positions, values, (grid_x, grid_y), method="linear")
    if field is None or not np.any(np.isfinite(field)):
        field = griddata(positions, values, (grid_x, grid_y), method="linear")

    if field is None or not np.any(np.isfinite(field)):
        return ax.scatter(
            positions[:, 0],
            positions[:, 1],
            c=np.clip(values, vmin, vmax),
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            s=18,
        )

    field = np.ma.masked_invalid(np.clip(field, vmin, vmax))
    return ax.imshow(
        field,
        extent=(x_min, x_max, y_min, y_max),
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="bicubic",
        resample=True,
        aspect="auto",
    )


def _scalar_cmap(name: str) -> Colormap:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("#f2f2f2")
    return cmap


def _structured_grid(
    positions: np.ndarray,
    values: np.ndarray,
    *,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    x_unique = np.unique(np.round(positions[:, 0] / tolerance) * tolerance)
    y_unique = np.unique(np.round(positions[:, 1] / tolerance) * tolerance)
    grid_size = x_unique.size * y_unique.size
    if grid_size < positions.shape[0] or positions.shape[0] / grid_size < 0.5:
        return None

    field = np.full((y_unique.size, x_unique.size), np.nan, dtype=float)
    x_lookup = {value: idx for idx, value in enumerate(x_unique)}
    y_lookup = {value: idx for idx, value in enumerate(y_unique)}
    for (x_val, y_val), scalar in zip(positions, values):
        x_key = round(x_val / tolerance) * tolerance
        y_key = round(y_val / tolerance) * tolerance
        field[y_lookup[y_key], x_lookup[x_key]] = scalar

    return x_unique, y_unique, field


def _field_resolution(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    *,
    long_axis_pixels: int = 420,
) -> tuple[int, int]:
    width = max(x_max - x_min, np.finfo(float).eps)
    height = max(y_max - y_min, np.finfo(float).eps)
    if width >= height:
        nx = long_axis_pixels
        ny = max(120, int(round(long_axis_pixels * height / width)))
    else:
        ny = long_axis_pixels
        nx = max(120, int(round(long_axis_pixels * width / height)))
    return nx, ny


def _robust_limits(values: np.ndarray, *, symmetric: bool = False) -> tuple[float, float]:
    vmin = float(np.nanpercentile(values, 2))
    vmax = float(np.nanpercentile(values, 98))
    if symmetric:
        bound = max(abs(vmin), abs(vmax))
        vmin, vmax = -bound, bound
    if vmin == vmax:
        vmin = float(np.nanmin(values))
        vmax = float(np.nanmax(values))
        if symmetric:
            bound = max(abs(vmin), abs(vmax))
            vmin, vmax = -bound, bound
    if vmin == vmax:
        vmax = vmin + 1.0
    return vmin, vmax


def _save_both(fig, stem: Path) -> list[str]:
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    for path in paths:
        fig.savefig(path, dpi=220)
    plt.close(fig)
    return [str(path) for path in paths]
