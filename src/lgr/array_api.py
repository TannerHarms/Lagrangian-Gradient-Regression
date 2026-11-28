"""Array-first LGR compute API.

This module is the first implementation slice of the future array-oriented
compute core. It intentionally keeps NumPy as the only required backend and
does not mutate pandas DataFrames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from lgr.core.dataframe import COL_KNN, COL_POSITIONS, COL_TIME
from lgr.regression.base import RegressionKernel
from lgr.regression.pseudoinverse import PseudoinverseRegression


@dataclass(frozen=True)
class TrajectoryData:
    """Dense or masked trajectory positions.

    Parameters
    ----------
    positions
        Particle positions with shape ``(n_particles, n_times, dim)``.
    times
        Time stamps with shape ``(n_times,)``.
    observed_mask
        Optional observation mask with shape ``(n_particles, n_times)``.
    """

    positions: np.ndarray
    times: np.ndarray
    observed_mask: np.ndarray
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def n_particles(self) -> int:
        return self.positions.shape[0]

    @property
    def n_times(self) -> int:
        return self.positions.shape[1]

    @property
    def dim(self) -> int:
        return self.positions.shape[2]


@dataclass(frozen=True)
class NeighborResult:
    """K-nearest-neighbor indices for array trajectories."""

    indices: np.ndarray
    mask: np.ndarray
    distances: np.ndarray


@dataclass(frozen=True)
class DeformationResult:
    """Local deformation gradients and supporting metadata."""

    F: np.ndarray
    valid: np.ndarray
    time_start: np.ndarray
    time_end: np.ndarray
    dt: np.ndarray
    time_indices: tuple[tuple[int, int], ...]
    neighbor_indices: np.ndarray
    neighbor_mask: np.ndarray
    trajectory: TrajectoryData | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MetricResult:
    """Array-first LCS metric result."""

    valid: np.ndarray
    cauchy_green: np.ndarray | None = None
    ftle: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ErrorResult:
    """Residual error diagnostics for array-first deformation results."""

    rms_residual: np.ndarray
    valid: np.ndarray
    normalized_residual: np.ndarray | None = None
    residual_vectors: np.ndarray | None = None
    residual_distribution: Mapping[str, np.ndarray] = field(default_factory=dict)
    directional_error: np.ndarray | None = None
    error_tensor: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def as_trajectory_data(
    positions: np.ndarray | TrajectoryData,
    times: np.ndarray | None = None,
    observed_mask: np.ndarray | None = None,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> TrajectoryData:
    """Normalize dense trajectory arrays into :class:`TrajectoryData`."""

    if isinstance(positions, TrajectoryData):
        if times is not None or observed_mask is not None:
            raise ValueError("times and observed_mask must not be passed with TrajectoryData")
        return positions

    pos = np.asarray(positions, dtype=float)
    if pos.ndim != 3:
        raise ValueError("positions must have shape (n_particles, n_times, dim)")

    if times is None:
        t = np.arange(pos.shape[1], dtype=float)
    else:
        t = np.asarray(times, dtype=float)
    if t.shape != (pos.shape[1],):
        raise ValueError("times must have shape (n_times,)")

    finite_positions = np.all(np.isfinite(pos), axis=2)
    if observed_mask is None:
        mask = finite_positions
    else:
        mask = np.asarray(observed_mask, dtype=bool)
        if mask.shape != pos.shape[:2]:
            raise ValueError("observed_mask must have shape (n_particles, n_times)")
        mask = mask & finite_positions

    return TrajectoryData(
        positions=pos,
        times=t,
        observed_mask=mask,
        metadata=dict(metadata or {}),
    )


def build_knn_neighbors(
    trajectories: TrajectoryData | np.ndarray,
    *,
    times: np.ndarray | None = None,
    observed_mask: np.ndarray | None = None,
    k: int,
    time_indices: Sequence[tuple[int, int]] | None = None,
    step_stride: int = 1,
) -> NeighborResult:
    """Build interval-wise nearest-neighbor indices using NumPy distances."""

    traj = as_trajectory_data(trajectories, times, observed_mask)
    if k < 1:
        raise ValueError("k must be at least 1")

    intervals = (
        _default_time_indices(traj, step_stride=step_stride)
        if time_indices is None
        else tuple(time_indices)
    )
    _validate_time_indices(intervals, traj.n_times)
    n_particles = traj.n_particles
    n_intervals = len(intervals)
    indices = np.full((n_particles, n_intervals, k), -1, dtype=int)
    mask = np.zeros((n_particles, n_intervals, k), dtype=bool)
    distances = np.full((n_particles, n_intervals, k), np.nan, dtype=float)

    for interval_idx, (idx0, idx1) in enumerate(intervals):
        valid = traj.observed_mask[:, idx0] & traj.observed_mask[:, idx1]
        candidate_idx = np.where(valid)[0]
        if candidate_idx.size < 2:
            continue
        pos0 = traj.positions[candidate_idx, idx0, :]

        # A kd-tree over the observed particles, queried in one batch. The
        # previous implementation looped in Python and computed the full
        # distance vector plus an argsort for every particle -- O(N^2 log N)
        # per interval, and 9x slower than this at only N = 400, widening as
        # N grows. The paper's own flow benchmarks bypassed this function and
        # called `cKDTree` directly for exactly that reason.
        n_local = candidate_idx.size
        tree = cKDTree(pos0)
        # k + 2: one slot for the self hit, one to see whether the k-th and
        # (k+1)-th neighbours are equidistant.
        n_query = min(k + 2, n_local)
        dist, nbr = tree.query(pos0, k=n_query)
        dist = dist.reshape(n_local, -1)
        nbr = nbr.reshape(n_local, -1)

        # Drop the self hit -- exactly one, located rather than assumed,
        # because coincident particles put several zero-distance hits first.
        rows = np.arange(n_local)
        is_self = nbr == rows[:, None]
        drop = np.zeros_like(is_self)
        has_self = is_self.any(axis=1)
        drop[rows[has_self], np.argmax(is_self, axis=1)[has_self]] = True
        keep = ~drop & np.isfinite(dist)

        # Order by (distance, particle index). The previous implementation
        # stable-sorted distances over ascending candidates, so ties resolved
        # to the lowest particle index; reproducing that keeps gridded
        # datasets -- which are dense with exact ties -- bit-for-bit stable.
        global_nbr = np.where(keep, candidate_idx[np.clip(nbr, 0, n_local - 1)], -1)
        sort_dist = np.where(keep, dist, np.inf)
        rank = np.lexsort((global_nbr, sort_dist), axis=1)
        ranked_idx = np.take_along_axis(global_nbr, rank, axis=1)
        ranked_dist = np.take_along_axis(sort_dist, rank, axis=1)
        ranked_keep = np.take_along_axis(keep, rank, axis=1)

        # A kd-tree returns *some* k nearest, so when the k-th and (k+1)-th
        # are equidistant it has already discarded part of that tie shell and
        # no amount of re-sorting can recover the lowest-index members. Those
        # rows -- and only those -- get an exact ball query over the whole
        # tie shell. On random clouds no row qualifies; on a regular grid most
        # do, which is exactly where the distinction matters.
        tied = np.zeros(n_local, dtype=bool)
        if ranked_dist.shape[1] > k:
            tied = (
                ranked_keep[:, k]
                & np.isclose(ranked_dist[:, k - 1], ranked_dist[:, k], rtol=0.0,
                             atol=0.0)
            )
        if np.any(tied):
            radius = ranked_dist[tied, k - 1]
            shells = tree.query_ball_point(pos0[tied], r=radius)
            for row, shell in zip(np.where(tied)[0], shells):
                members = np.asarray(shell, dtype=int)
                members = members[members != row]
                if members.size == 0:
                    continue
                member_dist = np.linalg.norm(pos0[members] - pos0[row], axis=1)
                member_global = candidate_idx[members]
                order = np.lexsort((member_global, member_dist))[:k]
                take = order.size
                ranked_idx[row, :take] = member_global[order]
                ranked_dist[row, :take] = member_dist[order]
                ranked_keep[row, :take] = True
                ranked_keep[row, take:] = False

        width = min(k, ranked_idx.shape[1])
        found = ranked_keep[:, :width]
        indices[candidate_idx, interval_idx, :width] = np.where(
            found, ranked_idx[:, :width], -1
        )
        mask[candidate_idx, interval_idx, :width] = found
        distances[candidate_idx, interval_idx, :width] = np.where(
            found, ranked_dist[:, :width], np.nan
        )

    return NeighborResult(indices=indices, mask=mask, distances=distances)


def fit_deformation(
    trajectories: TrajectoryData | np.ndarray,
    neighbors: NeighborResult | np.ndarray | None = None,
    *,
    times: np.ndarray | None = None,
    observed_mask: np.ndarray | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
    start_index: int | None = None,
    end_index: int | None = None,
    step_time: float | None = None,
    step_stride: int | None = None,
    k_neighbors: int | None = None,
    backend: str = "numpy",
    backend_options: Mapping[str, Any] | None = None,
    regression: RegressionKernel | None = None,
) -> DeformationResult:
    """Fit local first-order deformation gradients from trajectory arrays.

    The analysis window is given either as ``start_time``/``end_time`` (values
    matched against ``times``) or as ``start_index``/``end_index`` (row
    positions), never both. With neither, every consecutive interval is used.
    """

    traj = as_trajectory_data(trajectories, times, observed_mask)
    intervals = _select_time_indices(
        traj,
        start_time,
        end_time,
        step_time=step_time,
        step_stride=step_stride,
        start_index=start_index,
        end_index=end_index,
    )
    n_particles = traj.n_particles
    n_intervals = len(intervals)
    dim = traj.dim

    if regression is None:
        regression = PseudoinverseRegression()

    if backend == "jax":
        from lgr.backends.jax_lgr import fit_deformation_jax

        default_k = max(1, min(max(2 * dim, dim), max(1, n_particles - 1)))
        k = k_neighbors if k_neighbors is not None else default_k
        if isinstance(neighbors, NeighborResult):
            neighbor_indices_in = neighbors.indices
            neighbor_mask_in = neighbors.mask
        elif neighbors is None:
            neighbor_indices_in = None
            neighbor_mask_in = None
        else:
            neighbor_indices_in = np.asarray(neighbors, dtype=int)
            neighbor_mask_in = neighbor_indices_in >= 0
        opts = dict(backend_options or {})
        result = fit_deformation_jax(
            traj.positions,
            traj.times,
            traj.observed_mask,
            intervals,
            k_neighbors=k,
            regularization=getattr(regression, "_lam", None),
            neighbor_indices=neighbor_indices_in,
            neighbor_mask=neighbor_mask_in,
            query_block_size=int(opts.get("query_block_size", 4096)),
        )
        return DeformationResult(
            F=result["F"],
            valid=result["valid"],
            time_start=result["time_start"],
            time_end=result["time_end"],
            dt=result["dt"],
            time_indices=intervals,
            neighbor_indices=result["neighbor_indices"],
            neighbor_mask=result["neighbor_mask"],
            trajectory=traj,
            metadata={
                **result["metadata"],
                "regression": getattr(regression, "name", type(regression).__name__),
            },
        )

    _require_numpy_backend(backend)

    if neighbors is None:
        default_k = max(1, min(max(2 * dim, dim), max(1, n_particles - 1)))
        k = k_neighbors if k_neighbors is not None else default_k
        neighbor_result = build_knn_neighbors(traj, k=k, time_indices=intervals)
        neighbor_indices = neighbor_result.indices
        neighbor_mask = neighbor_result.mask
    elif isinstance(neighbors, NeighborResult):
        neighbor_indices = np.asarray(neighbors.indices, dtype=int)
        neighbor_mask = np.asarray(neighbors.mask, dtype=bool)
    else:
        neighbor_indices = np.asarray(neighbors, dtype=int)
        neighbor_mask = neighbor_indices >= 0

    if neighbor_indices.shape[:2] != (n_particles, n_intervals):
        raise ValueError("neighbors must have shape (n_particles, n_intervals, k)")
    if neighbor_indices.shape != neighbor_mask.shape:
        raise ValueError("neighbor indices and mask must have the same shape")

    F = np.full((n_particles, n_intervals, dim, dim), np.nan, dtype=float)
    valid_out = np.zeros((n_particles, n_intervals), dtype=bool)

    for interval_idx, (idx0, idx1) in enumerate(intervals):
        interval_valid = traj.observed_mask[:, idx0] & traj.observed_mask[:, idx1]
        pos0 = traj.positions[:, idx0, :]
        pos1 = traj.positions[:, idx1, :]
        for particle_idx in range(n_particles):
            if not interval_valid[particle_idx]:
                continue
            good = neighbor_mask[particle_idx, interval_idx]
            neigh = neighbor_indices[particle_idx, interval_idx, good]
            neigh = neigh[(neigh >= 0) & interval_valid[neigh]]
            if neigh.size < dim:
                continue

            X0 = (pos0[neigh] - pos0[particle_idx]).T
            X1 = (pos1[neigh] - pos1[particle_idx]).T
            if not (np.all(np.isfinite(X0)) and np.all(np.isfinite(X1))):
                continue
            if np.linalg.matrix_rank(X0) < dim:
                continue

            local_fit = regression(X0, X1)
            if hasattr(local_fit, "F"):
                if not bool(getattr(local_fit, "valid", True)):
                    continue
                F_i = np.asarray(getattr(local_fit, "F"), dtype=float)
            else:
                F_i = np.asarray(local_fit, dtype=float)
            if F_i.shape != (dim, dim) or not np.all(np.isfinite(F_i)):
                continue

            F[particle_idx, interval_idx] = F_i
            valid_out[particle_idx, interval_idx] = True

    time_start = np.array([traj.times[i0] for i0, _ in intervals], dtype=float)
    time_end = np.array([traj.times[i1] for _, i1 in intervals], dtype=float)
    return DeformationResult(
        F=F,
        valid=valid_out,
        time_start=time_start,
        time_end=time_end,
        dt=time_end - time_start,
        time_indices=intervals,
        neighbor_indices=neighbor_indices,
        neighbor_mask=neighbor_mask,
        trajectory=traj,
        metadata={
            "backend": "numpy",
            "regression": getattr(regression, "name", type(regression).__name__),
        },
    )


def compute_lcs_metrics(
    deformation: DeformationResult,
    *,
    metrics: Sequence[str] | str = ("ftle", "cauchy_green"),
    backend: str | None = None,
    backend_options: Mapping[str, Any] | None = None,
) -> MetricResult:
    """Compute array-first Cauchy-Green tensors and FTLE."""

    del backend_options
    metric_names = {"ftle", "cauchy_green"} if metrics == "all" else set(metrics)
    unknown = metric_names - {"ftle", "cauchy_green"}
    if unknown:
        raise ValueError(f"unsupported array metric(s): {sorted(unknown)}")

    if backend == "jax":
        from lgr.backends.jax_lgr import compute_lcs_metrics_jax

        result = compute_lcs_metrics_jax(
            deformation.F,
            deformation.valid,
            deformation.dt,
            metrics=metric_names,
        )
        return MetricResult(
            valid=result["valid"],
            cauchy_green=result["cauchy_green"],
            ftle=result["ftle"],
            metadata={"backend": "jax", "metrics": tuple(sorted(metric_names))},
        )

    _require_numpy_backend(backend or "numpy")

    F = deformation.F
    finite_F = np.all(np.isfinite(F), axis=(-2, -1))
    valid = deformation.valid & finite_F

    C = None
    if "cauchy_green" in metric_names or "ftle" in metric_names:
        C = np.matmul(np.swapaxes(F, -1, -2), F)
        C[~valid] = np.nan

    ftle = None
    if "ftle" in metric_names:
        lam_max = np.full(valid.shape, np.nan, dtype=float)
        if np.any(valid):
            lam_max[valid] = np.linalg.eigvalsh(C[valid])[..., -1]
        dt = np.abs(deformation.dt)[None, :]
        ftle = np.full(valid.shape, np.nan, dtype=float)
        pos = valid & np.isfinite(lam_max) & (lam_max > 0) & (dt > 0)
        ftle[pos] = np.log(lam_max[pos]) / (2.0 * np.broadcast_to(dt, valid.shape)[pos])

    return MetricResult(
        valid=valid,
        cauchy_green=C if "cauchy_green" in metric_names else None,
        ftle=ftle,
        metadata={"backend": "numpy", "metrics": tuple(sorted(metric_names))},
    )


def estimate_error(
    deformation: DeformationResult,
    trajectories: TrajectoryData | np.ndarray | None = None,
    neighbors: NeighborResult | np.ndarray | None = None,
    *,
    methods: Sequence[str] | str = ("residual",),
    keep_residual_vectors: bool = False,
    normalize: bool = True,
    backend: str | None = None,
    backend_options: Mapping[str, Any] | None = None,
) -> ErrorResult:
    """Estimate residual deformation error for an array deformation result."""

    del backend_options
    method_names = {methods} if isinstance(methods, str) else set(methods)
    if method_names != {"residual"}:
        raise ValueError("only residual error diagnostics are currently supported")

    if trajectories is None:
        if deformation.trajectory is None:
            raise ValueError("trajectories are required when deformation has no trajectory")
        traj = deformation.trajectory
    else:
        if isinstance(trajectories, TrajectoryData):
            traj = trajectories
        else:
            default_times = (
                deformation.trajectory.times if deformation.trajectory is not None else None
            )
            traj = as_trajectory_data(trajectories, default_times)

    if neighbors is None:
        neighbor_indices = deformation.neighbor_indices
        neighbor_mask = deformation.neighbor_mask
    elif isinstance(neighbors, NeighborResult):
        neighbor_indices = neighbors.indices
        neighbor_mask = neighbors.mask
    else:
        neighbor_indices = np.asarray(neighbors, dtype=int)
        neighbor_mask = neighbor_indices >= 0

    if backend == "jax":
        from lgr.backends.jax_lgr import estimate_error_jax

        result = estimate_error_jax(
            traj.positions,
            traj.observed_mask,
            deformation.F,
            deformation.valid,
            deformation.time_indices,
            neighbor_indices,
            neighbor_mask,
            normalize=normalize,
        )
        residual_distribution = {
            "count": result["count"],
            "mean": result["rms_residual"],
        }
        return ErrorResult(
            residual_vectors=None,
            rms_residual=result["rms_residual"],
            normalized_residual=result["normalized_residual"],
            residual_distribution=residual_distribution,
            directional_error=None,
            error_tensor=None,
            valid=result["valid"],
            metadata={"kind": "passive_deformation_residual", "backend": "jax"},
        )

    _require_numpy_backend(backend or "numpy")

    n_particles, n_intervals, k = neighbor_indices.shape
    if neighbor_mask.shape != neighbor_indices.shape:
        raise ValueError("neighbor indices and mask must have the same shape")
    if (n_particles, n_intervals) != deformation.valid.shape:
        raise ValueError("neighbor shape must match deformation result shape")
    dim = traj.dim
    residual_vectors = (
        np.full((n_particles, n_intervals, k, dim), np.nan, dtype=float)
        if keep_residual_vectors
        else None
    )
    rms = np.full((n_particles, n_intervals), np.nan, dtype=float)
    normalized = np.full_like(rms, np.nan) if normalize else None
    valid_out = np.zeros((n_particles, n_intervals), dtype=bool)
    error_tensor = np.full((n_particles, n_intervals, dim, dim), np.nan, dtype=float)
    dist = _empty_distribution(n_particles, n_intervals)

    for interval_idx, (idx0, idx1) in enumerate(deformation.time_indices):
        interval_valid = traj.observed_mask[:, idx0] & traj.observed_mask[:, idx1]
        pos0 = traj.positions[:, idx0, :]
        pos1 = traj.positions[:, idx1, :]
        for particle_idx in range(n_particles):
            if not deformation.valid[particle_idx, interval_idx]:
                continue

            good = neighbor_mask[particle_idx, interval_idx]
            neigh = neighbor_indices[particle_idx, interval_idx, good]
            neigh = neigh[(neigh >= 0) & interval_valid[neigh]]
            if neigh.size == 0:
                continue

            X0 = pos0[neigh] - pos0[particle_idx]
            X1 = pos1[neigh] - pos1[particle_idx]
            predicted = X0 @ deformation.F[particle_idx, interval_idx].T
            R = X1 - predicted
            finite = np.all(np.isfinite(R), axis=1)
            if not np.any(finite):
                continue

            R = R[finite]
            X0_valid = X0[finite]
            norms = np.linalg.norm(R, axis=1)
            rms_i = float(np.sqrt(np.mean(norms**2)))
            rms[particle_idx, interval_idx] = rms_i
            if normalize:
                h = float(np.sqrt(np.mean(np.sum(X0_valid**2, axis=1))))
                if np.isfinite(h) and h > 0.0:
                    # The dimensionless residual is exactly rho / h, where h
                    # is the initial-neighbourhood RMS radius.
                    normalized[particle_idx, interval_idx] = rms_i / h
            error_tensor[particle_idx, interval_idx] = np.mean(
                R[:, :, None] * R[:, None, :],
                axis=0,
            )
            _fill_distribution(dist, particle_idx, interval_idx, norms)
            if residual_vectors is not None:
                residual_vectors[particle_idx, interval_idx, : R.shape[0]] = R
            valid_out[particle_idx, interval_idx] = True

    return ErrorResult(
        residual_vectors=residual_vectors,
        rms_residual=rms,
        normalized_residual=normalized,
        residual_distribution=dist,
        directional_error=None,
        error_tensor=error_tensor,
        valid=valid_out,
        metadata={"kind": "passive_deformation_residual", "backend": "numpy"},
    )


def trajectory_data_from_dataframe(
    df: pd.DataFrame,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> TrajectoryData:
    """Convert the legacy time-oriented DataFrame into :class:`TrajectoryData`."""

    _validate_dataframe_columns(df, (COL_TIME, COL_POSITIONS))
    if len(df) == 0:
        raise ValueError("df must contain at least one time row")

    times = np.asarray(df[COL_TIME].to_numpy(), dtype=float)
    positions = np.stack([np.asarray(row, dtype=float) for row in df[COL_POSITIONS]])
    positions = np.moveaxis(positions, 0, 1)
    observed_mask = np.all(np.isfinite(positions), axis=2)

    return as_trajectory_data(
        positions,
        times,
        observed_mask,
        metadata={"source": "dataframe", **dict(metadata or {})},
    )


def neighbors_from_dataframe(df: pd.DataFrame) -> NeighborResult:
    """Convert legacy DataFrame KNN columns into array-core neighbors.

    The legacy KNN column includes the reference particle as the first entry.
    The returned ``NeighborResult`` excludes that self entry.
    """

    _validate_dataframe_columns(df, (COL_KNN, COL_POSITIONS))
    if len(df) == 0:
        raise ValueError("df must contain at least one time row")

    n_particles = np.asarray(df.iloc[0][COL_POSITIONS]).shape[0]
    interval_rows = max(0, len(df) - 1)
    max_neighbors = 0
    cleaned_rows: list[np.ndarray] = []

    for row_idx in range(interval_rows):
        knn = np.asarray(df.iloc[row_idx][COL_KNN])
        if knn.size == 0:
            cleaned = np.full((n_particles, 0), np.nan)
        elif knn.ndim != 2 or knn.shape[0] != n_particles:
            raise ValueError("each KNN row must have shape (n_particles, k_plus_self)")
        else:
            cleaned = knn[:, 1:]
        cleaned_rows.append(cleaned)
        max_neighbors = max(max_neighbors, cleaned.shape[1])

    indices = np.full((n_particles, interval_rows, max_neighbors), -1, dtype=int)
    mask = np.zeros((n_particles, interval_rows, max_neighbors), dtype=bool)
    distances = np.full((n_particles, interval_rows, max_neighbors), np.nan, dtype=float)

    for interval_idx, cleaned in enumerate(cleaned_rows):
        if cleaned.shape[1] == 0:
            continue
        valid = np.isfinite(cleaned)
        values = np.where(valid, cleaned, -1).astype(int)
        indices[:, interval_idx, : cleaned.shape[1]] = values
        mask[:, interval_idx, : cleaned.shape[1]] = valid

    return NeighborResult(indices=indices, mask=mask, distances=distances)


def fit_deformation_from_dataframe(
    df: pd.DataFrame,
    *,
    backend: str = "numpy",
    regression: RegressionKernel | None = None,
    use_dataframe_neighbors: bool = True,
) -> DeformationResult:
    """Fit array-core deformation gradients from a legacy DataFrame."""

    trajectories = trajectory_data_from_dataframe(df)
    neighbors = neighbors_from_dataframe(df) if use_dataframe_neighbors else None
    result = fit_deformation(
        trajectories,
        neighbors=neighbors,
        backend=backend,
        regression=regression,
    )
    metadata = {
        **dict(result.metadata),
        "source": "dataframe",
        "use_dataframe_neighbors": use_dataframe_neighbors,
    }
    return DeformationResult(
        F=result.F,
        valid=result.valid,
        time_start=result.time_start,
        time_end=result.time_end,
        dt=result.dt,
        time_indices=result.time_indices,
        neighbor_indices=result.neighbor_indices,
        neighbor_mask=result.neighbor_mask,
        trajectory=result.trajectory,
        metadata=metadata,
    )


def _default_time_indices(
    traj: TrajectoryData,
    *,
    step_stride: int = 1,
) -> tuple[tuple[int, int], ...]:
    if step_stride < 1:
        raise ValueError("step_stride must be at least 1")
    return tuple((i, i + step_stride) for i in range(traj.n_times - step_stride))


def _validate_time_indices(
    intervals: tuple[tuple[int, int], ...],
    n_times: int,
) -> None:
    for idx0, idx1 in intervals:
        if idx0 < 0 or idx1 < 0 or idx0 >= n_times or idx1 >= n_times:
            raise ValueError("time_indices contain an out-of-bounds time index")


def _select_time_indices(
    traj: TrajectoryData,
    start_time: float | None,
    end_time: float | None,
    *,
    step_time: float | None = None,
    step_stride: int | None = None,
    start_index: int | None = None,
    end_index: int | None = None,
) -> tuple[tuple[int, int], ...]:
    if (start_time is not None or end_time is not None) and (
        start_index is not None or end_index is not None
    ):
        raise ValueError(
            "pass either start_time/end_time or start_index/end_index, not both"
        )

    if start_index is not None or end_index is not None:
        if start_index is None or end_index is None:
            raise ValueError("start_index and end_index must be provided together")
        idx0 = _validate_index(traj.times, start_index, "start_index")
        idx1 = _validate_index(traj.times, end_index, "end_index")
    elif start_time is None and end_time is None:
        if step_stride is None:
            step_stride = _step_time_to_stride(traj.times, step_time)
        return _default_time_indices(traj, step_stride=step_stride)
    elif start_time is None or end_time is None:
        raise ValueError("start_time and end_time must be provided together")
    else:
        idx0 = _time_to_index(traj.times, start_time)
        idx1 = _time_to_index(traj.times, end_time)

    if idx1 <= idx0:
        raise ValueError("the end of the window must be after its start")
    return ((idx0, idx1),)


def _step_time_to_stride(times: np.ndarray, step_time: float | None) -> int:
    if step_time is None:
        return 1
    if step_time <= 0:
        raise ValueError("step_time must be positive")
    if times.size < 2:
        raise ValueError("at least two times are required")
    base_dt = np.median(np.diff(times))
    if base_dt <= 0:
        raise ValueError("times must be strictly increasing")
    stride = int(round(float(step_time) / float(base_dt)))
    if stride < 1:
        raise ValueError("step_time is smaller than the dataset time step")
    actual = float(times[stride] - times[0]) if stride < times.size else stride * float(base_dt)
    if not np.isclose(actual, step_time, rtol=1e-6, atol=1e-10):
        raise ValueError(
            f"step_time={step_time!r} is not an integer multiple of dataset time step"
        )
    return stride


def _validate_dataframe_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in df]
    if missing:
        raise ValueError(f"df is missing required column(s): {missing}")


def _time_to_index(times: np.ndarray, value: float) -> int:
    """Resolve a *time value* to its row index.

    ``value`` is always a time, never an index -- including when it is an
    ``int``. The two used to be conflated, which meant ``end_time=5`` on
    ``times = linspace(0, 5, 11)`` silently selected ``t = 2.5`` while
    ``end_time=5.0`` selected ``t = 5.0``. Use ``start_index``/``end_index``
    to address rows positionally.
    """

    matches = np.where(np.isclose(times, float(value), rtol=0.0, atol=1e-12))[0]
    if matches.size == 0:
        raise ValueError(
            f"time value {value!r} is not present in the trajectory times; "
            "pass start_index/end_index to select rows positionally"
        )
    return int(matches[0])


def _validate_index(times: np.ndarray, value: int, label: str) -> int:
    index = int(value)
    if index < 0:
        index += len(times)
    if not 0 <= index < len(times):
        raise ValueError(f"{label}={value!r} is out of bounds for {len(times)} times")
    return index


def _require_numpy_backend(backend: str) -> None:
    if backend in ("numpy", None):
        return
    if backend == "jax":
        return
    raise ValueError(f"unsupported backend: {backend!r}")


def _empty_distribution(n_particles: int, n_intervals: int) -> dict[str, np.ndarray]:
    dist = {
        "count": np.zeros((n_particles, n_intervals), dtype=int),
        "mean": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "median": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "q05": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "q25": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "q75": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "q95": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "max": np.full((n_particles, n_intervals), np.nan, dtype=float),
    }
    return dist


def _fill_distribution(
    dist: dict[str, np.ndarray],
    particle_idx: int,
    interval_idx: int,
    norms: np.ndarray,
) -> None:
    dist["count"][particle_idx, interval_idx] = norms.size
    dist["mean"][particle_idx, interval_idx] = float(np.mean(norms))
    dist["median"][particle_idx, interval_idx] = float(np.median(norms))
    q05, q25, q75, q95 = np.quantile(norms, [0.05, 0.25, 0.75, 0.95])
    dist["q05"][particle_idx, interval_idx] = float(q05)
    dist["q25"][particle_idx, interval_idx] = float(q25)
    dist["q75"][particle_idx, interval_idx] = float(q75)
    dist["q95"][particle_idx, interval_idx] = float(q95)
    dist["max"][particle_idx, interval_idx] = float(np.max(norms))
