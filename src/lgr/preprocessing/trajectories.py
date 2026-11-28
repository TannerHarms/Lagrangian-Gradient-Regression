"""
Pre-regression trajectory cleaning.

Functions in this module operate on ``list[Particle]`` *before* the data
enters the LGR pipeline (i.e. before ``generate_dataframe``).
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
from scipy.signal import savgol_filter

from lgr.core.particle import Particle

logger = logging.getLogger(__name__)


# ======================================================================
# Spatial outlier removal
# ======================================================================

def remove_outlier_particles(
    particles: list[Particle],
    *,
    max_speed: float | None = None,
    max_displacement: float | None = None,
    iqr_factor: float = 3.0,
) -> list[Particle]:
    """Remove entire trajectories that are statistical outliers.

    A particle is removed if **any** of the following hold:

    * Its maximum instantaneous speed exceeds *max_speed*.
    * Its total displacement (start → end) exceeds *max_displacement*.
    * Its total displacement lies more than ``iqr_factor × IQR`` above
      the 75th-percentile across all particles (automatic outlier fence).

    Parameters
    ----------
    particles : list[Particle]
        Input trajectory list (not modified in place).
    max_speed : float or None
        Hard speed cap in position-units per time-unit.  ``None`` disables.
    max_displacement : float or None
        Hard displacement cap.  ``None`` disables.
    iqr_factor : float
        Multiplier on the interquartile range for the automatic fence.
        Set to ``np.inf`` to disable the IQR test.

    Returns
    -------
    list[Particle]
        Filtered list (indices are **not** renumbered).
    """
    if not particles:
        return []

    displacements = np.array([
        np.linalg.norm(p.position[-1] - p.position[0])
        for p in particles
    ])

    # IQR fence
    q1, q3 = np.percentile(displacements, [25, 75])
    iqr = q3 - q1
    upper_fence = q3 + iqr_factor * iqr

    kept: list[Particle] = []
    n_speed = n_disp = n_iqr = 0

    for p, disp in zip(particles, displacements):
        # Speed check
        if max_speed is not None:
            dt = np.diff(p.time)
            dx = np.linalg.norm(np.diff(p.position, axis=0), axis=1)
            speeds = dx / np.maximum(dt, 1e-30)
            if np.any(speeds > max_speed):
                n_speed += 1
                continue

        # Hard displacement cap
        if max_displacement is not None and disp > max_displacement:
            n_disp += 1
            continue

        # IQR fence
        if disp > upper_fence:
            n_iqr += 1
            continue

        kept.append(p)

    n_removed = len(particles) - len(kept)
    if n_removed > 0:
        logger.info(
            "remove_outlier_particles: removed %d / %d "
            "(speed=%d, displacement=%d, IQR=%d)",
            n_removed, len(particles), n_speed, n_disp, n_iqr,
        )
    return kept


# ======================================================================
# Trajectory smoothing
# ======================================================================

def smooth_trajectories(
    particles: list[Particle],
    method: str = "savgol",
    *,
    window_length: int = 5,
    polyorder: int = 2,
) -> list[Particle]:
    """Temporally smooth particle position histories.

    Parameters
    ----------
    particles : list[Particle]
        Input trajectories (not modified — new ``Particle`` objects are
        returned).
    method : {"savgol", "moving_average"}
        ``"savgol"`` uses :func:`scipy.signal.savgol_filter`;
        ``"moving_average"`` uses a uniform boxcar convolution.
    window_length : int
        Window size (must be odd for Savitzky-Golay).  Trajectories
        shorter than *window_length* are returned unchanged.
    polyorder : int
        Polynomial order for Savitzky-Golay (ignored for moving average).

    Returns
    -------
    list[Particle]
        Smoothed Particle objects (same length as input).
    """
    result: list[Particle] = []
    for p in particles:
        if p.n_times < window_length:
            result.append(p)
            continue

        pos = p.position.copy()
        d = pos.shape[1]

        if method == "savgol":
            wl = window_length if window_length % 2 == 1 else window_length + 1
            for j in range(d):
                pos[:, j] = savgol_filter(pos[:, j], wl, polyorder)
        elif method == "moving_average":
            kernel = np.ones(window_length) / window_length
            for j in range(d):
                pos[:, j] = np.convolve(pos[:, j], kernel, mode="same")
        else:
            raise ValueError(f"Unknown smoothing method: {method!r}")

        vel = None
        if p.velocity is not None:
            vel = p.velocity.copy()
            if method == "savgol":
                wl = window_length if window_length % 2 == 1 else window_length + 1
                for j in range(d):
                    vel[:, j] = savgol_filter(vel[:, j], wl, polyorder)
            elif method == "moving_average":
                kernel = np.ones(window_length) / window_length
                for j in range(d):
                    vel[:, j] = np.convolve(vel[:, j], kernel, mode="same")

        result.append(Particle(
            position=pos, time=p.time.copy(),
            index=p.index, velocity=vel,
        ))

    logger.info("smooth_trajectories: method=%s, window=%d on %d particles",
                method, window_length, len(particles))
    return result


# ======================================================================
# Remove stalled / stuck particles
# ======================================================================

def remove_stalled_particles(
    particles: list[Particle],
    min_displacement: float = 1e-8,
) -> list[Particle]:
    """Remove particles with negligibly small total displacement.

    These often arise from land masks or NaN-filled regions where the
    interpolated velocity is zero.

    Parameters
    ----------
    particles : list[Particle]
        Input list.
    min_displacement : float
        Minimum acceptable ‖start − end‖.

    Returns
    -------
    list[Particle]
        Filtered list.
    """
    kept = [
        p for p in particles
        if np.linalg.norm(p.position[-1] - p.position[0]) >= min_displacement
    ]
    n_removed = len(particles) - len(kept)
    if n_removed > 0:
        logger.info("remove_stalled_particles: removed %d / %d",
                     n_removed, len(particles))
    return kept


# ======================================================================
# Domain clipping
# ======================================================================

def clip_to_domain(
    particles: list[Particle],
    bounds: Sequence[tuple[float, float]],
    *,
    drop: bool = False,
) -> list[Particle]:
    """Invalidate (NaN-fill) or drop particles that leave a bounding box.

    Parameters
    ----------
    particles : list[Particle]
        Input list.
    bounds : sequence of (min, max)
        One ``(lo, hi)`` pair per spatial dimension.
    drop : bool
        If ``True``, remove entire particles that ever leave the domain.
        If ``False`` (default), NaN-fill positions outside the box (the
        particle stays in the list but those time steps become invalid).

    Returns
    -------
    list[Particle]
        Cleaned list.
    """
    bounds_arr = np.asarray(bounds)  # (d, 2)
    result: list[Particle] = []
    n_dropped = 0

    for p in particles:
        inside = np.ones(p.n_times, dtype=bool)
        for j in range(p.dim):
            inside &= (p.position[:, j] >= bounds_arr[j, 0])
            inside &= (p.position[:, j] <= bounds_arr[j, 1])

        if drop and not np.all(inside):
            n_dropped += 1
            continue

        pos = p.position.copy()
        pos[~inside] = np.nan

        vel = p.velocity.copy() if p.velocity is not None else None
        if vel is not None:
            vel[~inside] = np.nan

        result.append(Particle(
            position=pos, time=p.time.copy(),
            index=p.index, velocity=vel,
        ))

    if n_dropped > 0:
        logger.info("clip_to_domain: dropped %d / %d particles",
                     n_dropped, len(particles))
    return result
