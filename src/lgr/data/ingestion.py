"""
Generic data ingestion — load trajectory data from CSV or Parquet files.

Provides :func:`from_csv` and :func:`from_parquet` factory functions that
create :class:`~lgr.core.particle.Particle` objects from tabular data.
The expected format is one row per observation with columns for particle
identifier, time, position coordinates, and (optionally) velocity
components.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from lgr.core.particle import Particle

logger = logging.getLogger(__name__)

# Default column names — user can override via *column_map*.
_DEFAULT_COLUMNS = {
    "id": "id",
    "time": "t",
    "x": "x",
    "y": "y",
    "z": "z",
    "u": "u",
    "v": "v",
    "w": "w",
}


def _particles_from_dataframe(
    df: pd.DataFrame,
    column_map: Mapping[str, str] | None = None,
) -> list[Particle]:
    """Convert a long-format DataFrame to a list of Particles.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format trajectory table.  Required columns: id, time, x, y.
        Optional: z (for 3-D), u/v/w (velocity components).
    column_map : dict, optional
        Custom mapping from *logical name* (``"id"``, ``"time"``, ``"x"``,
        ``"y"``, ``"z"``, ``"u"``, ``"v"``, ``"w"``) to actual column
        names in *df*.

    Returns
    -------
    list[Particle]
    """
    cmap = dict(_DEFAULT_COLUMNS)
    if column_map is not None:
        cmap.update(column_map)

    # Validate required columns
    for key in ("id", "time", "x", "y"):
        col = cmap[key]
        if col not in df.columns:
            raise ValueError(
                f"Required column '{col}' (logical name '{key}') not found "
                f"in DataFrame.  Available: {list(df.columns)}"
            )

    # Detect dimensionality
    has_z = cmap["z"] in df.columns
    dim = 3 if has_z else 2
    pos_cols = [cmap["x"], cmap["y"]]
    if has_z:
        pos_cols.append(cmap["z"])

    # Detect velocity columns
    vel_cols: list[str] = []
    if cmap["u"] in df.columns and cmap["v"] in df.columns:
        vel_cols = [cmap["u"], cmap["v"]]
        if has_z and cmap["w"] in df.columns:
            vel_cols.append(cmap["w"])
    has_vel = len(vel_cols) == dim

    # Sort by id then time for stable grouping
    id_col = cmap["id"]
    time_col = cmap["time"]
    df = df.sort_values([id_col, time_col])

    particles: list[Particle] = []
    for idx, (pid, group) in enumerate(df.groupby(id_col, sort=True)):
        times = group[time_col].to_numpy(dtype=np.float64)
        positions = group[pos_cols].to_numpy(dtype=np.float64)

        if len(times) < 2:
            logger.debug(
                "Particle %s has only %d snapshot(s) — skipping.", pid, len(times)
            )
            continue

        velocity: np.ndarray | None = None
        if has_vel:
            velocity = group[vel_cols].to_numpy(dtype=np.float64)

        particles.append(
            Particle(
                position=positions,
                time=times,
                index=idx,
                velocity=velocity,
            )
        )

    logger.info(
        "Loaded %d particles (%d-D%s) from %d rows.",
        len(particles),
        dim,
        " with velocity" if has_vel else "",
        len(df),
    )
    return particles


def from_csv(
    path: str | Path,
    column_map: Mapping[str, str] | None = None,
    **read_csv_kwargs,
) -> list[Particle]:
    """Load trajectory data from a CSV file.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file.
    column_map : dict, optional
        Map from logical column names (``"id"``, ``"time"``, ``"x"``,
        ``"y"``, ``"z"``, ``"u"``, ``"v"``, ``"w"``) to the actual column
        headers present in the file.  Defaults assume ``id, t, x, y``
        (and optionally ``z, u, v, w``).
    **read_csv_kwargs
        Additional keyword arguments forwarded to :func:`pandas.read_csv`
        (e.g. ``sep``, ``skiprows``, ``dtype``).

    Returns
    -------
    list[Particle]
        Ready for :func:`~lgr.core.dataframe.generate_dataframe`.

    Examples
    --------
    >>> from lgr.data.ingestion import from_csv
    >>> particles = from_csv("drifters.csv", column_map={"id": "drifter_id", "time": "timestamp"})
    """
    df = pd.read_csv(path, **read_csv_kwargs)
    return _particles_from_dataframe(df, column_map)


def from_parquet(
    path: str | Path,
    column_map: Mapping[str, str] | None = None,
    **read_parquet_kwargs,
) -> list[Particle]:
    """Load trajectory data from a Parquet file.

    Parameters
    ----------
    path : str or Path
        Path to the Parquet file.
    column_map : dict, optional
        Same semantics as :func:`from_csv`.
    **read_parquet_kwargs
        Additional keyword arguments forwarded to
        :func:`pandas.read_parquet`.

    Returns
    -------
    list[Particle]
    """
    df = pd.read_parquet(path, **read_parquet_kwargs)
    return _particles_from_dataframe(df, column_map)
