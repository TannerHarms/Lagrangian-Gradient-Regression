"""
Post-regression Jacobian / velocity-gradient cleaning.

Functions in this module operate on the pipeline DataFrame *after*
``compute_jacobians`` has been called.  They modify the ``relF`` and
``L`` columns in place.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from lgr.core.dataframe import COL_KNN, COL_L, COL_POSITIONS, COL_RELF

logger = logging.getLogger(__name__)


# ======================================================================
# Determinant-based Jacobian filter
# ======================================================================

def filter_jacobians_by_det(
    df: pd.DataFrame,
    *,
    min_det: float | None = 0.0,
    max_det: float | None = None,
    max_abs_det_deviation: float | None = None,
) -> int:
    """Discard deformation gradients with pathological determinants.

    A physically reasonable one-step F should have ``det(F) > 0``
    (no reflection) and ``det(F) ≈ 1`` for incompressible flows.
    This function NaN-fills the ``relF`` and ``L`` entries for any
    particle at any time step that violates the constraints.

    Parameters
    ----------
    df : pd.DataFrame
        Pipeline DataFrame with ``relF`` and ``L`` columns.
    min_det : float or None
        Reject F with ``det(F) < min_det``.  ``0.0`` (default) rejects
        reflections.  ``None`` disables.
    max_det : float or None
        Reject F with ``det(F) > max_det``.  ``None`` disables.
    max_abs_det_deviation : float or None
        Reject F with ``|det(F) - 1| > max_abs_det_deviation``.
        Useful for roughly incompressible flows.  ``None`` disables.

    Returns
    -------
    int
        Number of particle-steps that were rejected.
    """
    n_rejected = 0
    n_steps = len(df)

    for t in range(n_steps):
        F_arr = df.iloc[t].get(COL_RELF)
        L_arr = df.iloc[t].get(COL_L)
        if F_arr is None or L_arr is None:
            continue

        d, _, n_p = F_arr.shape
        for i in range(n_p):
            if np.any(np.isnan(F_arr[:, :, i])):
                continue
            det_F = np.linalg.det(F_arr[:, :, i])

            reject = False
            if min_det is not None and det_F < min_det:
                reject = True
            if max_det is not None and det_F > max_det:
                reject = True
            if max_abs_det_deviation is not None and abs(det_F - 1.0) > max_abs_det_deviation:
                reject = True

            if reject:
                F_arr[:, :, i] = np.nan
                L_arr[:, :, i] = np.nan
                n_rejected += 1

    if n_rejected > 0:
        logger.info("filter_jacobians_by_det: rejected %d particle-steps",
                     n_rejected)
    return n_rejected


# ======================================================================
# Velocity gradient temporal smoothing
# ======================================================================

def smooth_velocity_gradients(
    df: pd.DataFrame,
    method: str = "ema",
    *,
    alpha: float = 0.3,
    window: int = 3,
) -> None:
    """Temporally smooth the velocity gradient tensor *L* in place.

    The smoothing is applied **per-particle** along the time axis.

    Parameters
    ----------
    df : pd.DataFrame
        Pipeline DataFrame with ``L`` column.
    method : {"ema", "boxcar"}
        ``"ema"`` — exponential moving average with smoothing factor
        *alpha* (0 = no smoothing, 1 = no memory).
        ``"boxcar"`` — uniform sliding-window average of width *window*.
    alpha : float
        EMA smoothing factor (only used when ``method="ema"``).
    window : int
        Boxcar width (only used when ``method="boxcar"``).
    """
    n_steps = len(df)

    # Collect the L arrays into a list so we can index by time easily.
    L_list: list[np.ndarray | None] = []
    for t in range(n_steps):
        L_list.append(df.iloc[t].get(COL_L))

    # Determine particle count and dimension from first non-None entry
    d = n_p = 0
    for L in L_list:
        if L is not None:
            d, _, n_p = L.shape
            break
    if d == 0:
        return

    if method == "ema":
        # Forward-pass EMA per particle
        prev = np.full((d, d, n_p), np.nan)
        for t in range(n_steps):
            if L_list[t] is None:
                continue
            L_cur = L_list[t].copy()
            for i in range(n_p):
                if np.any(np.isnan(L_cur[:, :, i])):
                    continue
                if np.any(np.isnan(prev[:, :, i])):
                    prev[:, :, i] = L_cur[:, :, i]
                else:
                    L_cur[:, :, i] = (
                        alpha * L_cur[:, :, i]
                        + (1 - alpha) * prev[:, :, i]
                    )
                    prev[:, :, i] = L_cur[:, :, i]
            df.at[df.index[t], COL_L] = L_cur

    elif method == "boxcar":
        # Stack valid L arrays into (n_valid_steps, d, d, n_p)
        valid_indices = [t for t in range(n_steps) if L_list[t] is not None]
        if len(valid_indices) < window:
            return
        L_stack = np.array([L_list[t] for t in valid_indices])  # (T, d, d, N)

        hw = window // 2
        for k, t in enumerate(valid_indices):
            lo = max(0, k - hw)
            hi = min(len(valid_indices), k + hw + 1)
            smoothed = np.nanmean(L_stack[lo:hi], axis=0)
            df.at[df.index[t], COL_L] = smoothed.copy()
    else:
        raise ValueError(f"Unknown smoothing method: {method!r}")

    logger.info("smooth_velocity_gradients: method=%s on %d time steps",
                method, n_steps)


# ======================================================================
# Displacement coherence filter
# ======================================================================

def filter_displacement_coherence(
    df: pd.DataFrame,
    *,
    threshold: float = 3.0,
) -> int:
    """Reject particles whose one-step displacement deviates from neighbours.

    At each time step, for each particle *i* we compare its displacement
    vector to the **median** displacement of its K nearest neighbours.
    If the residual norm exceeds ``threshold × MAD`` (median absolute
    deviation) of the neighbourhood, ``relF[:,:,i]`` and ``L[:,:,i]``
    are NaN-filled.

    This is essentially a robust Z-score test on the displacement field
    and catches GPS jumps, boundary artefacts, and interpolation blow-ups.

    Parameters
    ----------
    df : pd.DataFrame
        Pipeline DataFrame with ``positions``, ``KNN``, ``relF``, ``L``.
    threshold : float
        Number of MAD units above the median to reject.

    Returns
    -------
    int
        Number of particle-steps rejected.
    """
    n_steps = len(df)
    n_rejected = 0

    for t in range(n_steps - 1):
        row0 = df.iloc[t]
        row1 = df.iloc[t + 1]
        pos0 = row0[COL_POSITIONS]
        pos1 = row1[COL_POSITIONS]
        knn = row0.get(COL_KNN)
        F_arr = row0.get(COL_RELF)
        L_arr = row0.get(COL_L)

        if knn is None or F_arr is None or len(knn) == 0:
            continue

        n_p = pos0.shape[0]
        disp = pos1 - pos0  # (n_p, d)

        for i in range(n_p):
            if np.any(np.isnan(F_arr[:, :, i])):
                continue
            if np.any(np.isnan(knn[i])):
                continue

            nidx = knn[i][1:]  # exclude self
            good = ~np.isnan(nidx)
            nidx_clean = nidx[good].astype(int)
            if len(nidx_clean) < 2:
                continue

            # Neighbour displacements
            n_disp = disp[nidx_clean]  # (M, d)
            valid_n = ~np.any(np.isnan(n_disp), axis=1)
            n_disp = n_disp[valid_n]
            if len(n_disp) < 2:
                continue

            # Median displacement and MAD
            med = np.median(n_disp, axis=0)
            deviations = np.linalg.norm(n_disp - med, axis=1)
            mad = np.median(deviations)
            if mad < 1e-30:
                mad = np.mean(deviations) + 1e-30

            # Test particle i
            d_i = disp[i]
            if np.any(np.isnan(d_i)):
                continue
            residual = np.linalg.norm(d_i - med)
            if residual > threshold * mad:
                F_arr[:, :, i] = np.nan
                L_arr[:, :, i] = np.nan
                n_rejected += 1

    if n_rejected > 0:
        logger.info(
            "filter_displacement_coherence: rejected %d particle-steps "
            "(threshold=%.1f MAD)", n_rejected, threshold,
        )
    return n_rejected
