"""Compare LGR-family FTLE fields across composition time steps."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree

from lgr.flows.gyre import DOUBLE_GYRE_DOMAIN, DoubleGyre

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lgr-matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


_DOMAIN = np.asarray(DOUBLE_GYRE_DOMAIN["domain"], dtype=float)
_DIM = 2
_METHODS = (
    ("lgr1", "1st order LGR"),
    ("poly2", "2nd order LGR"),
    ("poly4", "4th order LGR"),
    ("gp", "RBF GP"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--ny", type=int, default=50)
    parser.add_argument("--T", type=float, default=15.0)
    parser.add_argument("--base-dt", type=float, default=0.1)
    parser.add_argument(
        "--dt-values",
        nargs="+",
        type=float,
        default=(0.1, 0.5, 1.0, 3.0, 5.0, 15.0),
    )
    parser.add_argument("--k-neighbors", type=int, default=16)
    parser.add_argument("--polynomial-regularization", type=float, default=1.0e-10)
    parser.add_argument("--gp-kernel-length-scale", type=float, default=2.0)
    parser.add_argument("--gp-regularization", type=float, default=1.0e-8)
    parser.add_argument("--condition-threshold", type=float, default=1.0e14)
    parser.add_argument("--method", default="RK45")
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--max-step", type=float, default=0.02)
    args = parser.parse_args()

    summary = run_field_dt_comparison(
        args.output_dir,
        nx=args.nx,
        ny=args.ny,
        T=args.T,
        base_dt=args.base_dt,
        dt_values=args.dt_values,
        k_neighbors=args.k_neighbors,
        polynomial_regularization=args.polynomial_regularization,
        gp_kernel_length_scale=args.gp_kernel_length_scale,
        gp_regularization=args.gp_regularization,
        condition_threshold=args.condition_threshold,
        method=args.method,
        rtol=args.rtol,
        atol=args.atol,
        max_step=None if args.max_step <= 0.0 else args.max_step,
    )
    print(summary["summary_json"])


def run_field_dt_comparison(
    output_dir: str | Path,
    *,
    nx: int,
    ny: int,
    T: float,
    base_dt: float,
    dt_values: Sequence[float],
    k_neighbors: int,
    polynomial_regularization: float,
    gp_kernel_length_scale: float,
    gp_regularization: float,
    condition_threshold: float,
    method: str,
    rtol: float,
    atol: float,
    max_step: float | None,
) -> dict[str, Any]:
    if nx < 3 or ny < 3:
        raise ValueError("nx and ny must be at least 3")
    if T <= 0.0 or base_dt <= 0.0:
        raise ValueError("T and base_dt must be positive")
    required_neighbors = len(_polynomial_terms(4))
    if k_neighbors < required_neighbors:
        raise ValueError(
            f"k_neighbors must be at least {required_neighbors} for 4th-order LGR"
        )
    if polynomial_regularization < 0.0:
        raise ValueError("polynomial_regularization must be nonnegative")
    if gp_kernel_length_scale <= 0.0:
        raise ValueError("gp_kernel_length_scale must be positive")
    if gp_regularization < 0.0:
        raise ValueError("gp_regularization must be nonnegative")
    if condition_threshold <= 0.0:
        raise ValueError("condition_threshold must be positive")

    dt_tuple = tuple(float(value) for value in dt_values)
    _validate_time_steps(T, base_dt, dt_tuple)

    output = Path(output_dir)
    figure_dir = output / "figures"
    data_dir = output / "data"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    flow = DoubleGyre(parameters={})
    x = np.linspace(_DOMAIN[0, 0], _DOMAIN[0, 1], nx)
    y = np.linspace(_DOMAIN[1, 0], _DOMAIN[1, 1], ny)
    grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
    initial = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    times = np.arange(0.0, T + 0.5 * base_dt, base_dt, dtype=float)
    times[-1] = T

    t0 = time.perf_counter()
    positions = _integrate_positions_vectorized(
        flow,
        initial,
        times,
        method=method,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    trajectory_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    true_F = _integrate_variational_field_vectorized(
        flow,
        initial,
        T,
        method=method,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    reference_seconds = time.perf_counter() - t0
    true_ftle = _ftle_from_F_batch(true_F, T)

    method_arrays: dict[str, np.ndarray] = {}
    ftle_arrays: dict[str, np.ndarray] = {}
    f_error_arrays: dict[str, np.ndarray] = {}
    ftle_error_arrays: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    for dt in dt_tuple:
        stride = int(round(dt / base_dt))
        t0 = time.perf_counter()
        F_totals, valid_step_counts = _compose_lgr_methods(
            positions,
            stride=stride,
            k_neighbors=k_neighbors,
            polynomial_regularization=polynomial_regularization,
            gp_kernel_length_scale=gp_kernel_length_scale,
            gp_regularization=gp_regularization,
            condition_threshold=condition_threshold,
        )
        fit_seconds = time.perf_counter() - t0
        expected_step_count = (positions.shape[1] - 1) // stride
        for method_key, method_label in _METHODS:
            array_key = _array_key(method_key, dt)
            F_total = F_totals[method_key]
            ftle = _ftle_from_F_batch(F_total, T)
            f_error = np.linalg.norm(F_total - true_F, axis=(1, 2))
            ftle_error = ftle - true_ftle
            valid = (
                np.isfinite(f_error)
                & np.isfinite(ftle)
                & (valid_step_counts[method_key] == expected_step_count)
            )

            method_arrays[array_key] = F_total
            ftle_arrays[array_key] = ftle
            f_error_arrays[array_key] = f_error
            ftle_error_arrays[array_key] = ftle_error
            finite_f_error = f_error[valid]
            finite_ftle_error = np.abs(ftle_error[valid])
            rows.append({
                "method": method_key,
                "method_label": method_label,
                "dt": float(dt),
                "stride": int(stride),
                "step_count": int(expected_step_count),
                "valid_fraction": float(np.mean(valid)),
                "F_error_mean": _finite_mean(finite_f_error),
                "F_error_median": _finite_median(finite_f_error),
                "F_error_q25": _finite_percentile(finite_f_error, 25.0),
                "F_error_q75": _finite_percentile(finite_f_error, 75.0),
                "F_error_max": _finite_max(finite_f_error),
                "ftle_error_mean_abs": _finite_mean(finite_ftle_error),
                "ftle_error_median_abs": _finite_median(finite_ftle_error),
                "ftle_error_max_abs": _finite_max(finite_ftle_error),
                "fit_seconds": float(fit_seconds),
            })

    stats_csv = output / "stats.csv"
    _write_stats_csv(stats_csv, rows)
    data_path = data_dir / "double_gyre_lgr_field_dt_comparison.npz"
    _save_npz(
        data_path,
        x=x,
        y=y,
        times=times,
        positions=positions,
        true_F=true_F,
        true_ftle=true_ftle,
        dt_values=np.asarray(dt_tuple, dtype=float),
        method_arrays=method_arrays,
        ftle_arrays=ftle_arrays,
        f_error_arrays=f_error_arrays,
        ftle_error_arrays=ftle_error_arrays,
    )

    figures = {
        "ftle_fields": str(figure_dir / "ftle_fields.png"),
        "F_error_fields": str(figure_dir / "F_error_fields.png"),
        "true_ftle": str(figure_dir / "true_ftle.png"),
    }
    _plot_ftle_fields(
        x,
        y,
        ftle_arrays,
        dt_tuple,
        _METHODS,
        Path(figures["ftle_fields"]),
        true_ftle=true_ftle,
    )
    _plot_f_error_fields(
        x,
        y,
        f_error_arrays,
        dt_tuple,
        _METHODS,
        Path(figures["F_error_fields"]),
    )
    _plot_single_field(
        x,
        y,
        true_ftle,
        Path(figures["true_ftle"]),
        title="Reference FTLE from variational equation",
        label="FTLE",
        cmap="inferno",
    )

    summary = {
        "artifact_type": "double_gyre_lgr_field_dt_comparison",
        "flow": "double_gyre",
        "grid": {"nx": int(nx), "ny": int(ny), "particle_count": int(nx * ny)},
        "T": float(T),
        "base_dt": float(base_dt),
        "dt_values": list(dt_tuple),
        "k_neighbors": int(k_neighbors),
        "methods": [{"key": key, "label": label} for key, label in _METHODS],
        "polynomial_regularization": float(polynomial_regularization),
        "gp_kernel_length_scale": float(gp_kernel_length_scale),
        "gp_regularization": float(gp_regularization),
        "condition_threshold": float(condition_threshold),
        "method": method,
        "rtol": float(rtol),
        "atol": float(atol),
        "max_step": None if max_step is None else float(max_step),
        "trajectory_seconds": float(trajectory_seconds),
        "reference_seconds": float(reference_seconds),
        "statistics": rows,
        "stats_csv": str(stats_csv),
        "data": {"npz": str(data_path)},
        "figures": figures,
    }
    summary_json = output / "summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_json"] = str(summary_json)
    _write_summary_md(output / "summary.md", summary)
    return summary


def _validate_time_steps(T: float, base_dt: float, dt_values: Sequence[float]) -> None:
    base_steps = T / base_dt
    if not np.isclose(round(base_steps), base_steps):
        raise ValueError("base_dt must divide T")
    for dt in dt_values:
        stride = dt / base_dt
        steps = T / dt
        if not np.isclose(round(stride), stride):
            raise ValueError("every dt must be an integer multiple of base_dt")
        if not np.isclose(round(steps), steps):
            raise ValueError("every dt must divide T")


def _integrate_positions_vectorized(
    flow: DoubleGyre,
    initial: np.ndarray,
    times: np.ndarray,
    *,
    method: str,
    rtol: float,
    atol: float,
    max_step: float | None,
) -> np.ndarray:
    n_particles = initial.shape[0]
    y0 = initial.T.ravel()

    def rhs(t: float, y_flat: np.ndarray) -> np.ndarray:
        state = y_flat.reshape(_DIM, n_particles)
        velocity = flow.velocity(state, t)
        return np.asarray(velocity, dtype=float).reshape(-1)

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
        raise RuntimeError(f"trajectory integration failed: {sol.message}")
    positions = sol.y.T.reshape(times.size, _DIM, n_particles).transpose(2, 0, 1)
    return np.clip(positions, _DOMAIN[:, 0], _DOMAIN[:, 1])


def _integrate_variational_field_vectorized(
    flow: DoubleGyre,
    initial: np.ndarray,
    T: float,
    *,
    method: str,
    rtol: float,
    atol: float,
    max_step: float | None,
) -> np.ndarray:
    n_particles = initial.shape[0]
    y0 = np.concatenate([
        initial.T.ravel(),
        np.broadcast_to(np.eye(_DIM)[:, :, None], (_DIM, _DIM, n_particles)).ravel(),
    ])

    def rhs(t: float, y_flat: np.ndarray) -> np.ndarray:
        state = y_flat[: _DIM * n_particles].reshape(_DIM, n_particles)
        Phi = y_flat[_DIM * n_particles :].reshape(_DIM, _DIM, n_particles)
        velocity = np.asarray(flow.velocity(state, t), dtype=float)
        gradient = np.asarray(flow.gradient(state, t), dtype=float)
        dPhi = np.einsum("ijn,jkn->ikn", gradient, Phi)
        return np.concatenate([velocity.ravel(), dPhi.ravel()])

    kwargs: dict[str, float] = {"rtol": float(rtol), "atol": float(atol)}
    if max_step is not None:
        kwargs["max_step"] = float(max_step)
    sol = solve_ivp(
        rhs,
        (0.0, float(T)),
        y0,
        method=method,
        t_eval=[float(T)],
        **kwargs,
    )
    if not sol.success:
        raise RuntimeError(f"variational integration failed: {sol.message}")
    return sol.y[_DIM * n_particles :, -1].reshape(_DIM, _DIM, n_particles).transpose(2, 0, 1)


def _compose_lgr_methods(
    positions: np.ndarray,
    *,
    stride: int,
    k_neighbors: int,
    polynomial_regularization: float,
    gp_kernel_length_scale: float,
    gp_regularization: float,
    condition_threshold: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    n_particles = positions.shape[0]
    F_totals = {
        key: np.broadcast_to(np.eye(_DIM), (n_particles, _DIM, _DIM)).copy()
        for key, _ in _METHODS
    }
    valid = {key: np.ones(n_particles, dtype=bool) for key, _ in _METHODS}
    valid_step_counts = {
        key: np.zeros(n_particles, dtype=int)
        for key, _ in _METHODS
    }
    for idx0 in range(0, positions.shape[1] - 1, stride):
        idx1 = idx0 + stride
        pos0 = positions[:, idx0, :]
        pos1 = positions[:, idx1, :]
        tree = cKDTree(pos0)
        _, indices = tree.query(pos0, k=k_neighbors + 1)
        neighbors = indices[:, 1:]
        X0 = pos0[neighbors] - pos0[:, None, :]
        X1 = pos1[neighbors] - pos1[:, None, :]
        step_results = {
            "lgr1": _fit_first_order_lgr_batch(X0, X1),
            "poly2": _fit_polynomial_lgr_batch(
                X0,
                X1,
                order=2,
                regularization=polynomial_regularization,
                condition_threshold=condition_threshold,
            ),
            "poly4": _fit_polynomial_lgr_batch(
                X0,
                X1,
                order=4,
                regularization=polynomial_regularization,
                condition_threshold=condition_threshold,
            ),
            "gp": _fit_anchored_gp_lgr_batch(
                X0,
                X1,
                kernel_length_scale=gp_kernel_length_scale,
                regularization=gp_regularization,
                condition_threshold=condition_threshold,
            ),
        }
        for method_key, (F_step, step_valid) in step_results.items():
            valid[method_key] &= step_valid
            F_totals[method_key][step_valid] = np.einsum(
                "nij,njk->nik",
                F_step[step_valid],
                F_totals[method_key][step_valid],
            )
            valid_step_counts[method_key][step_valid] += 1
    for method_key in F_totals:
        F_totals[method_key][~valid[method_key]] = np.nan
    return F_totals, valid_step_counts


def _fit_first_order_lgr_batch(
    X0: np.ndarray,
    X1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    gram = np.einsum("nka,nkb->nab", X0, X0)
    rhs = np.einsum("nka,nkb->nab", X1, X0)
    det = gram[:, 0, 0] * gram[:, 1, 1] - gram[:, 0, 1] * gram[:, 1, 0]
    valid = np.isfinite(det) & (np.abs(det) > 1.0e-20)
    F = np.full((X0.shape[0], _DIM, _DIM), np.nan, dtype=float)
    if np.any(valid):
        inv = np.empty_like(gram[valid])
        det_v = det[valid]
        inv[:, 0, 0] = gram[valid, 1, 1] / det_v
        inv[:, 1, 1] = gram[valid, 0, 0] / det_v
        inv[:, 0, 1] = -gram[valid, 0, 1] / det_v
        inv[:, 1, 0] = -gram[valid, 1, 0] / det_v
        F[valid] = np.einsum("nij,njk->nik", rhs[valid], inv)
    valid &= np.all(np.isfinite(F), axis=(1, 2))
    return F, valid


def _fit_polynomial_lgr_batch(
    X0: np.ndarray,
    X1: np.ndarray,
    *,
    order: int,
    regularization: float,
    condition_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    terms = _polynomial_terms(order)
    term_count = len(terms)
    h = np.sqrt(np.mean(np.sum(X0**2, axis=2), axis=1))
    valid = np.isfinite(h) & (h > np.finfo(float).eps)
    F = np.full((X0.shape[0], _DIM, _DIM), np.nan, dtype=float)
    if X0.shape[1] < term_count or not np.any(valid):
        return F, np.zeros(X0.shape[0], dtype=bool)

    xi = np.zeros_like(X0)
    xi[valid] = X0[valid] / h[valid, None, None]
    psi = _evaluate_polynomial_terms(xi, terms)
    valid_idx = np.where(valid)[0]
    if valid_idx.size:
        singular_values = np.linalg.svd(psi[valid], compute_uv=False)
        smax = singular_values[:, 0]
        smin = singular_values[:, -1]
        rank_tol = np.maximum(psi.shape[1], term_count) * np.finfo(float).eps * smax
        full_rank = smin > rank_tol
        condition = np.divide(
            smax,
            smin,
            out=np.full_like(smax, np.inf),
            where=smin > 0.0,
        )
        local_valid = full_rank & np.isfinite(condition) & (condition <= condition_threshold)
        valid[valid_idx[~local_valid]] = False
    if not np.any(valid):
        return F, valid
    gram = np.einsum("nkm,nkl->nml", psi, psi)
    if regularization > 0.0:
        gram = gram + regularization * np.eye(term_count)[None, :, :]
    rhs = np.einsum("nkm,nkd->nmd", psi, X1)
    try:
        coeff = np.linalg.solve(gram[valid], rhs[valid])
    except np.linalg.LinAlgError:
        coeff = np.full((int(np.sum(valid)), term_count, _DIM), np.nan, dtype=float)
        coeff[:] = np.einsum(
            "nmk,nkd->nmd",
            np.linalg.pinv(psi[valid]),
            X1[valid],
        )

    valid_idx = np.where(valid)[0]
    ix = terms.index((1, 0))
    iy = terms.index((0, 1))
    F[valid_idx, :, 0] = coeff[:, ix, :] / h[valid_idx, None]
    F[valid_idx, :, 1] = coeff[:, iy, :] / h[valid_idx, None]
    valid &= np.all(np.isfinite(F), axis=(1, 2))
    return F, valid


def _fit_anchored_gp_lgr_batch(
    X0: np.ndarray,
    X1: np.ndarray,
    *,
    kernel_length_scale: float,
    regularization: float,
    condition_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    h = np.sqrt(np.mean(np.sum(X0**2, axis=2), axis=1))
    valid = np.isfinite(h) & (h > np.finfo(float).eps)
    F = np.full((X0.shape[0], _DIM, _DIM), np.nan, dtype=float)
    if not np.any(valid):
        return F, valid

    xi = np.zeros_like(X0)
    xi[valid] = X0[valid] / h[valid, None, None]
    xi_v = xi[valid]
    X1_v = X1[valid]
    diff = xi_v[:, :, None, :] - xi_v[:, None, :, :]
    sq_dist = np.sum(diff**2, axis=3)
    ell2 = kernel_length_scale**2
    k_xy = np.exp(-sq_dist / (2.0 * ell2))
    k0 = np.exp(-np.sum(xi_v**2, axis=2) / (2.0 * ell2))
    kernel = k_xy - k0[:, :, None] - k0[:, None, :] + 1.0
    if regularization > 0.0:
        kernel = kernel + regularization * np.eye(X0.shape[1])[None, :, :]
    condition = np.linalg.cond(kernel)
    local_valid = np.isfinite(condition) & (condition <= condition_threshold)
    if not np.any(local_valid):
        return F, np.zeros(X0.shape[0], dtype=bool)
    xi_v = xi_v[local_valid]
    X1_v = X1_v[local_valid]
    k0 = k0[local_valid]
    kernel = kernel[local_valid]
    valid_idx = np.where(valid)[0][local_valid]
    try:
        alpha = np.linalg.solve(kernel, X1_v)
    except np.linalg.LinAlgError:
        alpha = np.einsum("nmk,nkd->nmd", np.linalg.pinv(kernel), X1_v)
    d1 = np.transpose(xi_v * k0[:, :, None] / ell2, (0, 2, 1))
    F[valid_idx] = np.einsum(
        "nko,nik,n->noi",
        alpha,
        d1,
        1.0 / h[valid_idx],
    )
    valid &= np.all(np.isfinite(F), axis=(1, 2))
    return F, valid


def _polynomial_terms(order: int) -> tuple[tuple[int, int], ...]:
    terms: list[tuple[int, int]] = []
    for degree in range(1, order + 1):
        for x_power in range(degree, -1, -1):
            terms.append((x_power, degree - x_power))
    return tuple(terms)


def _evaluate_polynomial_terms(
    xi: np.ndarray,
    terms: tuple[tuple[int, int], ...],
) -> np.ndarray:
    columns = [
        (xi[:, :, 0] ** x_power) * (xi[:, :, 1] ** y_power)
        for x_power, y_power in terms
    ]
    return np.stack(columns, axis=2)


def _ftle_from_F_batch(F: np.ndarray, T: float) -> np.ndarray:
    ftle = np.full(F.shape[0], np.nan, dtype=float)
    finite = np.all(np.isfinite(F), axis=(1, 2))
    if not np.any(finite):
        return ftle
    C = np.einsum("nji,njk->nik", F[finite], F[finite])
    eigenvalues = np.linalg.eigvalsh(C)
    lam = eigenvalues[:, -1]
    ok = lam > 0.0
    finite_idx = np.where(finite)[0]
    ftle[finite_idx[ok]] = np.log(np.sqrt(lam[ok])) / abs(float(T))
    return ftle


def _save_npz(path: Path, **arrays: Any) -> None:
    flat: dict[str, Any] = {}
    for key, value in arrays.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                flat[f"{key}_{subkey}"] = subvalue
        else:
            flat[key] = value
    np.savez_compressed(path, **flat)


def _plot_ftle_fields(
    x: np.ndarray,
    y: np.ndarray,
    fields: dict[str, np.ndarray],
    dt_values: Sequence[float],
    methods: Sequence[tuple[str, str]],
    output_path: Path,
    *,
    true_ftle: np.ndarray,
) -> None:
    values = np.concatenate([
        true_ftle,
        *[
            fields[_array_key(method_key, dt)]
            for method_key, _ in methods
            for dt in dt_values
        ],
    ])
    finite = values[np.isfinite(values)]
    vmin = float(np.nanpercentile(finite, 1.0))
    vmax = float(np.nanpercentile(finite, 99.0))
    fig, axes = plt.subplots(
        len(methods),
        len(dt_values),
        figsize=(3.0 * len(dt_values), 2.25 * len(methods)),
        constrained_layout=True,
        squeeze=False,
    )
    image = None
    for row_idx, (method_key, method_label) in enumerate(methods):
        for col_idx, dt in enumerate(dt_values):
            ax = axes[row_idx, col_idx]
            image = ax.imshow(
                fields[_array_key(method_key, dt)].reshape(y.size, x.size),
                origin="lower",
                extent=[x[0], x[-1], y[0], y[-1]],
                cmap="inferno",
                vmin=vmin,
                vmax=vmax,
                aspect="equal",
            )
            if row_idx == 0:
                ax.set_title(f"dt = {dt:g}")
            if col_idx == 0:
                ax.set_ylabel(method_label)
            else:
                ax.set_yticklabels([])
            if row_idx == len(methods) - 1:
                ax.set_xlabel("x")
            else:
                ax.set_xticklabels([])
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label="FTLE")
    fig.suptitle("LGR-family FTLE fields, T = 15")
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_f_error_fields(
    x: np.ndarray,
    y: np.ndarray,
    fields: dict[str, np.ndarray],
    dt_values: Sequence[float],
    methods: Sequence[tuple[str, str]],
    output_path: Path,
) -> None:
    values = np.concatenate([
        fields[_array_key(method_key, dt)]
        for method_key, _ in methods
        for dt in dt_values
    ])
    finite = values[np.isfinite(values) & (values > 0.0)]
    vmin = max(float(np.nanpercentile(finite, 1.0)), 1.0e-8)
    vmax = float(np.nanpercentile(finite, 99.0))
    fig, axes = plt.subplots(
        len(methods),
        len(dt_values),
        figsize=(3.0 * len(dt_values), 2.25 * len(methods)),
        constrained_layout=True,
        squeeze=False,
    )
    image = None
    for row_idx, (method_key, method_label) in enumerate(methods):
        for col_idx, dt in enumerate(dt_values):
            ax = axes[row_idx, col_idx]
            image = ax.imshow(
                fields[_array_key(method_key, dt)].reshape(y.size, x.size),
                origin="lower",
                extent=[x[0], x[-1], y[0], y[-1]],
                cmap="magma",
                norm=LogNorm(vmin=vmin, vmax=vmax),
                aspect="equal",
            )
            if row_idx == 0:
                ax.set_title(f"dt = {dt:g}")
            if col_idx == 0:
                ax.set_ylabel(method_label)
            else:
                ax.set_yticklabels([])
            if row_idx == len(methods) - 1:
                ax.set_xlabel("x")
            else:
                ax.set_xticklabels([])
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label=r"$||F_{LGR} - F_{true}||_F$")
    fig.suptitle("LGR-family deformation-gradient error, T = 15")
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_single_field(
    x: np.ndarray,
    y: np.ndarray,
    field: np.ndarray,
    output_path: Path,
    *,
    title: str,
    label: str,
    cmap: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.5), constrained_layout=True)
    image = ax.imshow(
        field.reshape(y.size, x.size),
        origin="lower",
        extent=[x[0], x[-1], y[0], y[-1]],
        cmap=cmap,
        aspect="equal",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label=label)
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _write_stats_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary_md(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Double Gyre LGR Field dt Comparison",
        "",
        (
            f"Grid: `{summary['grid']['ny']} x {summary['grid']['nx']}` "
            f"(`{summary['grid']['particle_count']}` particles), `T={summary['T']}`."
        ),
        (
            f"Trajectories are generated once at base dt `{summary['base_dt']}`; "
            "each LGR case reuses those snapshots and composes local fits."
        ),
        (
            f"K-nearest neighbors: `{summary['k_neighbors']}`; reference F is "
            "from the exact variational equation."
        ),
        (
            "Methods: "
            + ", ".join(str(item["label"]) for item in summary["methods"])
            + "."
        ),
        "",
        "| method | dt | steps | valid fraction | F error mean | F error median | F error q25-q75 | FTLE abs error mean | fit seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["statistics"]:
        lines.append(
            f"| {row['method_label']} | "
            f"{row['dt']:.6g} | {row['step_count']} | "
            f"{row['valid_fraction']:.6g} | "
            f"{row['F_error_mean']:.6g} | "
            f"{row['F_error_median']:.6g} | "
            f"{row['F_error_q25']:.6g}-{row['F_error_q75']:.6g} | "
            f"{row['ftle_error_mean_abs']:.6g} | "
            f"{row['fit_seconds']:.6g} |"
        )
    lines.extend(["", "Figures:"])
    for name, figure in summary["figures"].items():
        lines.append(f"- `{name}`: `{figure}`")
    lines.extend([
        "",
        "Data:",
        f"- `npz`: `{summary['data']['npz']}`",
        f"- `stats_csv`: `{summary['stats_csv']}`",
        "",
        (
            f"Trajectory integration seconds: `{summary['trajectory_seconds']:.6g}`; "
            f"reference integration seconds: `{summary['reference_seconds']:.6g}`."
        ),
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _finite_mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size else float("nan")


def _finite_median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def _finite_percentile(values: np.ndarray, percentile: float) -> float:
    finite = values[np.isfinite(values)]
    return float(np.percentile(finite, percentile)) if finite.size else float("nan")


def _finite_max(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.max(finite)) if finite.size else float("nan")


def _array_key(method_key: str, dt: float) -> str:
    dt_key = f"dt_{float(dt):.8g}".replace(".", "p")
    return f"{method_key}_{dt_key}"


if __name__ == "__main__":
    main()
