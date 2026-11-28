"""
DataFrame construction from particle data.

Converts a list of :class:`~lgr.core.particle.Particle` objects into a
time-oriented :class:`pandas.DataFrame` with KNN neighbourhood information.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from lgr.core.particle import Particle

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column name constants — use these instead of magic strings throughout the
# package so that renaming a column requires changing only one place.
# ---------------------------------------------------------------------------

COL_TIME = "time"
COL_INFRAME = "inframe"
COL_VALID = "valid"
COL_INDICES = "indices"
COL_POSITIONS = "positions"
COL_KNN = "KNN"
COL_RELF = "relF"
COL_L = "L"
COL_VORTICITY = "vorticity"
COL_C = "C"
COL_FTLE = "ftle"
COL_LAVD = "lavd"
COL_DRA = "dra"
COL_SCALAR_FIELDS = "ScalarFields"

DATAFRAME_COLUMNS = [COL_TIME, COL_INFRAME, COL_VALID, COL_INDICES,
                     COL_POSITIONS, COL_KNN]


def generate_dataframe(
    particles: Sequence[Particle],
    k_neighbours: int,
    t_range: tuple[float, float] | None = None,
    stride: int = 1,
) -> pd.DataFrame:
    """Convert a particle list into a time-oriented DataFrame.

    Each row of the returned DataFrame corresponds to a single time step and
    contains arrays indexed by particle.

    Parameters
    ----------
    particles : Sequence[Particle]
        Lagrangian particles.  Particles with fewer than 2 snapshots are
        silently dropped.
    k_neighbours : int
        Number of nearest neighbours *K* used for Jacobian regression.
        Internally augmented by 1 because the query point is its own
        nearest neighbour.
    t_range : tuple of float, optional
        ``(t_min, t_max)`` — only keep time steps strictly inside this
        window.
    stride : int, optional
        Keep every *stride*-th time step.  Use this to decouple the
        regression time step from the (finer) integration time step.
        A larger stride increases *Δt* in *L = (F − I)/Δt*, reducing
        noise amplification at the cost of temporal resolution.
        ``1`` (default) keeps all time steps.

    Returns
    -------
    pd.DataFrame
        Columns: ``time``, ``inframe``, ``valid``, ``indices``,
        ``positions``, ``KNN``.
    """
    # Sanitise inputs
    particles = [p for p in particles if p.n_times > 1]
    if len(particles) == 0:
        raise ValueError("No valid particles (all have ≤1 snapshot).")

    K = k_neighbours + 1  # self is its own neighbour
    d = particles[0].dim
    n_particles = len(particles)

    # Collect all unique time stamps across every particle
    all_times: set[float] = set()
    for p in particles:
        all_times.update(p.time.tolist())
    utimes = np.sort(np.array(list(all_times)))

    if t_range is not None:
        utimes = utimes[(utimes > t_range[0]) & (utimes < t_range[1])]

    # Subsample time steps (stride > 1 gives coarser regression Δt)
    if stride > 1:
        idx = np.arange(0, len(utimes), stride)
        # Always include the last time step so the full window is available
        if idx[-1] != len(utimes) - 1:
            idx = np.append(idx, len(utimes) - 1)
        utimes = utimes[idx]

    time_lookup: list[dict[float, int]] = [
        {float(t): idx for idx, t in enumerate(p.time)}
        for p in particles
    ]

    rows: list[dict] = []

    for c, t in enumerate(utimes):
        if c % 25 == 0:
            logger.info("KNN: t = %.4f", t)

        inframe = np.zeros(n_particles, dtype=np.int32)
        valid = np.zeros(n_particles, dtype=np.int32)
        indices = np.arange(n_particles, dtype=np.int32)
        positions = np.full((n_particles, d), np.nan)

        t_key = float(t)
        t_next_key = float(utimes[c + 1]) if c < len(utimes) - 1 else None

        for i, p in enumerate(particles):
            tidx = time_lookup[i].get(t_key)
            if tidx is None:
                continue
            inframe[i] = 1
            positions[i, :] = p.position[tidx, :]

            # A particle is *valid* when it also exists at the next time step
            if t_next_key is not None and t_next_key in time_lookup[i]:
                valid[i] = 1

        # Last row: no KNN needed
        if c == len(utimes) - 1:
            rows.append({
                COL_TIME: t,
                COL_INFRAME: inframe,
                COL_VALID: valid,
                COL_INDICES: indices,
                COL_POSITIONS: positions,
                COL_KNN: np.array([]),
            })
            break

        # KNN on valid positions only -----------------------------------
        knn = np.full((n_particles, K), np.nan)
        valid_mask = valid == 1
        valid_pos = positions[valid_mask]
        valid_idx = indices[valid_mask]

        if valid_pos.shape[0] >= K:
            try:
                neigh = NearestNeighbors(n_neighbors=K).fit(valid_pos)
                knn_indices = neigh.kneighbors(valid_pos, return_distance=False)
                for i, v in enumerate(valid_idx):
                    knn[v, :] = valid_idx[knn_indices[i]]
            except Exception:
                logger.warning("KNN failed at t = %.4f", t)

        rows.append({
            COL_TIME: t,
            COL_INFRAME: inframe,
            COL_VALID: valid,
            COL_INDICES: indices,
            COL_POSITIONS: positions,
            COL_KNN: knn,
        })

    df = pd.DataFrame(rows, columns=DATAFRAME_COLUMNS)
    return df
