"""Optional JAX backend for array-first LGR operations."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def fit_deformation_jax(
    positions: np.ndarray,
    times: np.ndarray,
    observed_mask: np.ndarray,
    time_indices: Sequence[tuple[int, int]],
    *,
    k_neighbors: int,
    regularization: float | None = None,
    neighbor_indices: np.ndarray | None = None,
    neighbor_mask: np.ndarray | None = None,
    query_block_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Fit local deformation gradients with batched JAX linear algebra."""

    jax, jnp = _require_jax()
    pos = jnp.asarray(positions)
    mask_obs = jnp.asarray(observed_mask, dtype=bool)
    n_particles, _, dim = positions.shape
    n_intervals = len(time_indices)
    k = int(k_neighbors)

    F_out = []
    valid_out = []
    neigh_out = []
    neigh_mask_out = []

    for interval_idx, (idx0, idx1) in enumerate(time_indices):
        valid_particles = mask_obs[:, idx0] & mask_obs[:, idx1]
        pos0 = pos[:, idx0, :]
        pos1 = pos[:, idx1, :]
        if neighbor_indices is None:
            neigh_i, neigh_mask_i = _knn_interval(
                pos0,
                valid_particles,
                k=k,
                query_block_size=query_block_size,
            )
        else:
            neigh_i = jnp.asarray(neighbor_indices[:, interval_idx, :], dtype=jnp.int32)
            if neighbor_mask is None:
                neigh_mask_i = neigh_i >= 0
            else:
                neigh_mask_i = jnp.asarray(neighbor_mask[:, interval_idx, :], dtype=bool)
            safe = jnp.clip(neigh_i, 0, n_particles - 1)
            neigh_mask_i = neigh_mask_i & (neigh_i >= 0) & valid_particles[safe]
            neigh_i = safe

        F_i, valid_i = _fit_interval(
            pos0,
            pos1,
            valid_particles,
            neigh_i,
            neigh_mask_i,
            regularization=regularization,
            dim=dim,
        )
        F_out.append(F_i)
        valid_out.append(valid_i)
        neigh_out.append(neigh_i)
        neigh_mask_out.append(neigh_mask_i)

    F = jnp.stack(F_out, axis=1)
    valid = jnp.stack(valid_out, axis=1)
    neighbors = jnp.stack(neigh_out, axis=1)
    neighbors_mask = jnp.stack(neigh_mask_out, axis=1)
    time_start = np.array([times[i0] for i0, _ in time_indices], dtype=float)
    time_end = np.array([times[i1] for _, i1 in time_indices], dtype=float)
    return {
        "F": np.asarray(F),
        "valid": np.asarray(valid),
        "time_start": time_start,
        "time_end": time_end,
        "dt": time_end - time_start,
        "neighbor_indices": np.asarray(neighbors),
        "neighbor_mask": np.asarray(neighbors_mask),
        "metadata": {
            "backend": "jax",
            "query_block_size": int(query_block_size),
        },
    }


def compute_lcs_metrics_jax(
    F: np.ndarray,
    valid: np.ndarray,
    dt: np.ndarray,
    *,
    metrics: set[str],
) -> dict[str, np.ndarray | None]:
    """Compute Cauchy-Green and FTLE arrays with JAX."""

    _, jnp = _require_jax()
    F_j = jnp.asarray(F)
    valid_j = jnp.asarray(valid, dtype=bool) & jnp.all(jnp.isfinite(F_j), axis=(-2, -1))
    C = None
    if "cauchy_green" in metrics or "ftle" in metrics:
        C_j = jnp.swapaxes(F_j, -1, -2) @ F_j
        C_j = jnp.where(valid_j[..., None, None], C_j, jnp.nan)
        C = np.asarray(C_j)

    ftle = None
    if "ftle" in metrics:
        lam = jnp.linalg.eigvalsh(C_j)[..., -1]
        dt_j = jnp.abs(jnp.asarray(dt))[None, :]
        pos = valid_j & jnp.isfinite(lam) & (lam > 0.0) & (dt_j > 0.0)
        ftle_j = jnp.where(pos, jnp.log(lam) / (2.0 * dt_j), jnp.nan)
        ftle = np.asarray(ftle_j)
    return {"valid": np.asarray(valid_j), "cauchy_green": C, "ftle": ftle}


def estimate_error_jax(
    positions: np.ndarray,
    observed_mask: np.ndarray,
    F: np.ndarray,
    valid: np.ndarray,
    time_indices: Sequence[tuple[int, int]],
    neighbor_indices: np.ndarray,
    neighbor_mask: np.ndarray,
    *,
    normalize: bool = True,
) -> dict[str, np.ndarray]:
    """Estimate residual errors with JAX."""

    _, jnp = _require_jax()
    pos = jnp.asarray(positions)
    obs = jnp.asarray(observed_mask, dtype=bool)
    F_j = jnp.asarray(F)
    valid_j = jnp.asarray(valid, dtype=bool)
    neigh = jnp.asarray(neighbor_indices, dtype=jnp.int32)
    neigh_mask = jnp.asarray(neighbor_mask, dtype=bool)

    rms_out = []
    norm_out = []
    valid_out = []
    count_out = []
    for interval_idx, (idx0, idx1) in enumerate(time_indices):
        pos0 = pos[:, idx0, :]
        pos1 = pos[:, idx1, :]
        interval_valid = obs[:, idx0] & obs[:, idx1]
        neigh_i = jnp.clip(neigh[:, interval_idx, :], 0, positions.shape[0] - 1)
        mask_i = neigh_mask[:, interval_idx, :] & interval_valid[neigh_i]
        X0 = jnp.where(mask_i[..., None], pos0[neigh_i] - pos0[:, None, :], 0.0)
        X1 = jnp.where(mask_i[..., None], pos1[neigh_i] - pos1[:, None, :], 0.0)
        predicted = jnp.einsum("nkd,ndh->nkh", X0, jnp.swapaxes(F_j[:, interval_idx], -1, -2))
        residual = jnp.where(mask_i[..., None], X1 - predicted, 0.0)
        count = jnp.sum(mask_i, axis=1)
        sq = jnp.sum(residual**2, axis=2)
        rms = jnp.sqrt(jnp.sum(sq, axis=1) / jnp.maximum(count, 1))
        valid_i = valid_j[:, interval_idx] & (count > 0) & jnp.isfinite(rms)
        rms = jnp.where(valid_i, rms, jnp.nan)
        if normalize:
            h = jnp.sqrt(
                jnp.sum(jnp.sum(jnp.where(mask_i[..., None], X0, 0.0) ** 2, axis=2), axis=1)
                / jnp.maximum(count, 1)
            )
            normalized = jnp.where(
                valid_i & (h > 0.0), rms / h, jnp.nan
            )
        else:
            normalized = jnp.full_like(rms, jnp.nan)
        rms_out.append(rms)
        norm_out.append(normalized)
        valid_out.append(valid_i)
        count_out.append(count)

    return {
        "rms_residual": np.asarray(jnp.stack(rms_out, axis=1)),
        "normalized_residual": np.asarray(jnp.stack(norm_out, axis=1)),
        "valid": np.asarray(jnp.stack(valid_out, axis=1)),
        "count": np.asarray(jnp.stack(count_out, axis=1)),
    }


def _knn_interval(pos0, valid_particles, *, k: int, query_block_size: int):
    jax, jnp = _require_jax()
    n_particles = pos0.shape[0]
    indices = []
    masks = []

    @jax.jit
    def block_knn(query, query_ids):
        diff = query[:, None, :] - pos0[None, :, :]
        dist2 = jnp.sum(diff * diff, axis=2)
        self_mask = query_ids[:, None] == jnp.arange(n_particles)[None, :]
        dist2 = jnp.where(valid_particles[None, :] & ~self_mask, dist2, jnp.inf)
        values, idx = jax.lax.top_k(-dist2, k)
        return idx.astype(jnp.int32), jnp.isfinite(-values)

    for start in range(0, n_particles, query_block_size):
        stop = min(start + query_block_size, n_particles)
        idx, mask = block_knn(pos0[start:stop], jnp.arange(start, stop))
        indices.append(idx)
        masks.append(mask)
    return jnp.concatenate(indices, axis=0), jnp.concatenate(masks, axis=0)


def _fit_interval(
    pos0,
    pos1,
    valid_particles,
    neighbor_indices,
    neighbor_mask,
    *,
    regularization: float | None,
    dim: int,
):
    _, jnp = _require_jax()
    safe = jnp.clip(neighbor_indices, 0, pos0.shape[0] - 1)
    mask = neighbor_mask & valid_particles[:, None]
    X0 = jnp.where(mask[..., None], pos0[safe] - pos0[:, None, :], 0.0)
    X1 = jnp.where(mask[..., None], pos1[safe] - pos1[:, None, :], 0.0)
    count = jnp.sum(mask, axis=1)

    if regularization is None or regularization == 0:
        A = jnp.linalg.pinv(X0) @ X1
    else:
        gram = jnp.swapaxes(X0, -1, -2) @ X0
        cross = jnp.swapaxes(X0, -1, -2) @ X1
        ridge = float(regularization) * jnp.maximum(count, 1)[:, None, None] * jnp.eye(dim)
        A = jnp.linalg.solve(gram + ridge, cross)
    F = jnp.swapaxes(A, -1, -2)
    valid = valid_particles & (count >= dim) & jnp.all(jnp.isfinite(F), axis=(-2, -1))
    F = jnp.where(valid[:, None, None], F, jnp.nan)
    return F, valid


def _require_jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError(
            "JAX is required for backend='jax'. Install with `pip install "
            "lgr[gpu]` on CUDA systems or `pip install lgr[jax]` for CPU JAX."
        ) from exc
    return jax, jnp
