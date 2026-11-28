"""
NOAA Global Drifter Program (GDP) data via ERDDAP.

Retrieves surface-drifter trajectory data from the NOAA/AOML/IFREMER ERDDAP
server and converts it to :class:`~lgr.core.particle.Particle` objects
that can be fed directly into the LGR pipeline.

The default dataset is the **hourly GDP (QC)** product hosted at
``https://erddap.ifremer.fr/erddap`` (dataset: ``drifter_hourly_qc``).

Dependencies
------------
This module requires the ``requests`` package (usually already installed)
and ``pandas``.  No additional packages beyond the standard ``lgr``
requirements are needed.

Examples
--------
>>> from lgr.data import ERDDAPDrifterSource
>>> src = ERDDAPDrifterSource()
>>> particles = src.fetch_particles(
...     lon_range=(-80, -70),
...     lat_range=(25, 35),
...     time_range=("2020-01-01", "2020-01-15"),
...     max_drifters=50,
... )
>>> len(particles)  # up to 50
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Sequence

import numpy as np
import pandas as pd

from lgr.core.particle import Particle
from lgr.data.base import OceanDataSource

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default ERDDAP endpoint and dataset
# ---------------------------------------------------------------------------

# Primary: IFREMER ERDDAP hosts the full NOAA Global Drifter Program archive.
# Fallback: NOAA PMEL (dataset name differs — kept here for reference).
_DEFAULT_SERVER = "https://erddap.ifremer.fr/erddap"
_DEFAULT_DATASET = "drifter_hourly_qc"

# Alternative servers / datasets for reference:
#   NOAA PMEL  : https://data.pmel.noaa.gov/pmel/erddap  / GDP_Interpolated_drifter
#   CoastWatch : https://coastwatch.pfeg.noaa.gov/erddap


def _iso(dt: str | datetime) -> str:
    """Ensure an ISO-8601 string for ERDDAP queries."""
    if isinstance(dt, datetime):
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(dt)


class ERDDAPDrifterSource(OceanDataSource):
    """Fetch drifter trajectories from the NOAA Global Drifter Program via ERDDAP.

    The default source is the IFREMER ERDDAP server
    (``https://erddap.ifremer.fr/erddap``, dataset ``drifter_hourly_qc``),
    which hosts the full GDP archive with hourly positions.

    Parameters
    ----------
    server : str
        Base URL of the ERDDAP server.
    dataset : str
        ERDDAP dataset ID.
    """


    def __init__(
        self,
        server: str = _DEFAULT_SERVER,
        dataset: str = _DEFAULT_DATASET,
    ) -> None:
        self._server = server.rstrip("/")
        self._dataset = dataset

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fetch(
        self,
        lon_range: tuple[float, float] = (-180, 180),
        lat_range: tuple[float, float] = (-90, 90),
        time_range: tuple[str, str] | None = None,
        max_drifters: int | None = None,
        variables: Sequence[str] = ("longitude", "latitude", "time", "ID"),
    ) -> pd.DataFrame:
        """Download drifter data as a :class:`pandas.DataFrame`.

        Parameters
        ----------
        lon_range : tuple of float
            ``(lon_min, lon_max)`` in degrees East.
        lat_range : tuple of float
            ``(lat_min, lat_max)`` in degrees North.
        time_range : tuple of str, optional
            ``("start", "end")`` as ISO-8601 strings
            (e.g. ``("2020-01-01", "2020-02-01")``).
        max_drifters : int, optional
            Maximum number of unique drifter IDs to return.
        variables : sequence of str
            Columns to request.

        Returns
        -------
        pd.DataFrame
            Raw drifter data with requested columns.
        """
        try:
            import requests  # noqa: F811
        except ImportError as exc:
            raise ImportError(
                "The 'requests' package is required for ERDDAPDrifterSource. "
                "Install it with:  pip install requests"
            ) from exc

        var_str = ",".join(variables)
        constraints: list[str] = []

        constraints.append(f"longitude>={lon_range[0]}")
        constraints.append(f"longitude<={lon_range[1]}")
        constraints.append(f"latitude>={lat_range[0]}")
        constraints.append(f"latitude<={lat_range[1]}")

        if time_range is not None:
            constraints.append(f"time>={_iso(time_range[0])}")
            constraints.append(f"time<={_iso(time_range[1])}")

        constraint_str = "&".join(constraints)
        url = (
            f"{self._server}/tabledap/{self._dataset}.csv"
            f"?{var_str}&{constraint_str}"
            "&orderBy(%22ID,time%22)"
        )

        logger.info("ERDDAP query: %s", url)

        import time as _time

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=120)
                resp.raise_for_status()
                break
            except requests.exceptions.RequestException as exc:
                last_exc = exc
                wait = 5 * (attempt + 1)
                logger.warning(
                    "ERDDAP request failed (attempt %d/3): %s — "
                    "retrying in %d s …",
                    attempt + 1, exc, wait,
                )
                _time.sleep(wait)
        else:
            raise type(last_exc)(  # type: ignore[arg-type]
                f"ERDDAP request failed after 3 attempts: {last_exc}"
            ) from last_exc

        # ERDDAP CSV has two header rows: column names + units
        lines = resp.text.strip().split("\n")
        if len(lines) < 3:
            logger.warning("ERDDAP returned no data rows.")
            return pd.DataFrame(columns=list(variables))

        data_lines = lines[2:]  # skip units row
        from io import StringIO

        raw = pd.read_csv(
            StringIO("\n".join([lines[0]] + data_lines)),
            parse_dates=["time"] if "time" in variables else False,
        )

        if max_drifters is not None and "ID" in raw.columns:
            unique_ids = raw["ID"].unique()[:max_drifters]
            raw = raw[raw["ID"].isin(unique_ids)]

        logger.info(
            "Fetched %d rows for %d drifters.",
            len(raw),
            raw["ID"].nunique() if "ID" in raw.columns else -1,
        )
        return raw

    def to_particles(
        self,
        lon_range: tuple[float, float] = (-180, 180),
        lat_range: tuple[float, float] = (-90, 90),
        time_range: tuple[str, str] | None = None,
        max_drifters: int | None = None,
    ) -> list[Particle]:
        """Fetch drifter data and convert to :class:`Particle` objects.

        Positions are ``(longitude, latitude)`` in degrees and times are
        converted to fractional days since the first observation.

        Parameters are the same as :meth:`fetch`.
        """
        raw = self.fetch(
            lon_range=lon_range,
            lat_range=lat_range,
            time_range=time_range,
            max_drifters=max_drifters,
        )

        if raw.empty:
            return []

        particles: list[Particle] = []
        t0 = raw["time"].min()

        for idx, (drifter_id, grp) in enumerate(raw.groupby("ID")):
            grp = grp.sort_values("time")
            lon = grp["longitude"].values
            lat = grp["latitude"].values
            times = grp["time"].values

            # Convert to fractional days since t0
            dt_days = (times - np.datetime64(t0)) / np.timedelta64(1, "D")

            positions = np.column_stack([lon, lat])
            particles.append(
                Particle(position=positions, time=dt_days, index=idx)
            )

        logger.info("Created %d Particle objects from drifter data.", len(particles))
        return particles

    # Alias
    fetch_particles = to_particles
