"""
Gridded ocean velocity fields — interpolated from remote or local datasets.

Wraps a 2-D (lon, lat) or 3-D (lon, lat, depth) time-varying velocity
field stored in NetCDF / OPeNDAP into an object compatible with the
:class:`~lgr.flows.base.FlowBase` interface, so that trajectory
integration and the LGR pipeline work transparently on real-world data.

Dependencies
------------
This module requires **xarray** (and optionally **netcdf4** or **h5netcdf**
for OPeNDAP / local NetCDF access).  Install them with::

    pip install xarray netcdf4

Supported sources
-----------------
* **OSCAR** — NASA/NOAA Ocean Surface Current Analysis Real-time
  (https://podaac.jpl.nasa.gov/dataset/OSCAR_L4_OC_INTERIM_V2.0)
* **CMEMS / Copernicus** — GLORYS12 reanalysis
  (requires Copernicus Marine credentials)
* **Any CF-compliant NetCDF / OPeNDAP** with (u, v) on a regular grid.

Examples
--------
>>> from lgr.data import GriddedVelocityField
>>> gvf = GriddedVelocityField.from_opendap(
...     url="https://opendap.jpl.nasa.gov/...",
...     u_var="u", v_var="v",
... )
>>> vel = gvf.velocity(np.array([-75.0, 30.0]), t=5.0)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from lgr.flows.base import FlowBase

logger = logging.getLogger(__name__)


class GriddedVelocityField(FlowBase):
    """Velocity field interpolated from gridded (lon, lat, time) data.

    At its core this class wraps a pair of
    :class:`scipy.interpolate.RegularGridInterpolator` objects (one per
    velocity component) and presents the standard ``FlowBase`` interface.

    Construction helpers
    --------------------
    Use :meth:`from_xarray` or :meth:`from_opendap` rather than the raw
    constructor:

    * :meth:`from_xarray` — build from an existing ``xarray.Dataset``.
    * :meth:`from_opendap` — open a remote OPeNDAP URL and build.

    Parameters
    ----------
    lon : np.ndarray
        1-D longitude vector (ascending), shape ``(Nx,)``.
    lat : np.ndarray
        1-D latitude vector (ascending), shape ``(Ny,)``.
    time : np.ndarray
        1-D time vector (fractional days or seconds), shape ``(Nt,)``.
    u_data : np.ndarray
        Zonal velocity, shape ``(Nt, Ny, Nx)``.
    v_data : np.ndarray
        Meridional velocity, shape ``(Nt, Ny, Nx)``.
    time_units : str
        Description of time units (metadata only).
    """

    _name = "gridded_velocity"

    def __init__(
        self,
        lon: np.ndarray,
        lat: np.ndarray,
        time: np.ndarray,
        u_data: np.ndarray,
        v_data: np.ndarray,
        *,
        time_units: str = "days",
        source: str = "gridded",
        periodic: tuple[bool, bool] = (False, False),
    ) -> None:
        super().__init__(parameters={
            "time_units": time_units,
            "source": source,
        })
        self._lon = np.asarray(lon, dtype=np.float64)
        self._lat = np.asarray(lat, dtype=np.float64)
        self._time = np.asarray(time, dtype=np.float64)
        self._time_units = time_units
        self._periodic = tuple(bool(flag) for flag in periodic)

        # Replace NaNs with 0 for interpolation stability
        u_clean = np.nan_to_num(np.asarray(u_data, dtype=np.float64), nan=0.0)
        v_clean = np.nan_to_num(np.asarray(v_data, dtype=np.float64), nan=0.0)

        # Build interpolators — (time, lat, lon) ordering
        self._u_interp = RegularGridInterpolator(
            (self._time, self._lat, self._lon),
            u_clean,
            method="linear",
            bounds_error=False,
            fill_value=0.0,
        )
        self._v_interp = RegularGridInterpolator(
            (self._time, self._lat, self._lon),
            v_clean,
            method="linear",
            bounds_error=False,
            fill_value=0.0,
        )

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_xarray(
        cls,
        ds: Any,
        u_var: str = "u",
        v_var: str = "v",
        lon_var: str = "longitude",
        lat_var: str = "latitude",
        time_var: str = "time",
        time_units: str = "days since first record",
        depth_idx: int | None = 0,
    ) -> GriddedVelocityField:
        """Build from an ``xarray.Dataset``.

        Parameters
        ----------
        ds : xarray.Dataset
            Dataset with (u, v) velocity components on a (time, lat, lon)
            grid.  If a depth dimension exists, select one level with
            *depth_idx*.
        u_var, v_var : str
            Variable names for zonal and meridional velocity.
        lon_var, lat_var, time_var : str
            Coordinate variable names.
        time_units : str
            Label for time dimension units.
        depth_idx : int or None
            Index along the depth dimension to select.  ``None`` means
            the data has no depth dimension.
        """
        import xarray as xr  # noqa: F811 — deferred import

        lon = ds[lon_var].values
        lat = ds[lat_var].values
        t_raw = ds[time_var].values

        # Convert time to fractional days since first record
        t0 = t_raw[0]
        if np.issubdtype(t_raw.dtype, np.datetime64):
            time_days = (t_raw - t0) / np.timedelta64(1, "D")
        else:
            time_days = np.asarray(t_raw, dtype=np.float64)

        u_da = ds[u_var]
        v_da = ds[v_var]

        # Select depth if present
        if depth_idx is not None:
            depth_dims = [d for d in u_da.dims if d not in (time_var, lat_var, lon_var)]
            if depth_dims:
                u_da = u_da.isel({depth_dims[0]: depth_idx})
                v_da = v_da.isel({depth_dims[0]: depth_idx})

        u_data = u_da.transpose(time_var, lat_var, lon_var).values
        v_data = v_da.transpose(time_var, lat_var, lon_var).values

        return cls(
            lon=lon, lat=lat, time=time_days,
            u_data=u_data, v_data=v_data,
            time_units=time_units,
            source="xarray",
        )

    @classmethod
    def from_opendap(
        cls,
        url: str,
        u_var: str = "u",
        v_var: str = "v",
        lon_var: str = "longitude",
        lat_var: str = "latitude",
        time_var: str = "time",
        lon_range: tuple[float, float] | None = None,
        lat_range: tuple[float, float] | None = None,
        time_range: tuple[str, str] | None = None,
        depth_idx: int | None = 0,
    ) -> GriddedVelocityField:
        """Open an OPeNDAP URL and build a velocity field.

        Parameters
        ----------
        url : str
            OPeNDAP / NetCDF URL (or local file path).
        lon_range, lat_range : tuple of float, optional
            Spatial subsetting in degrees.
        time_range : tuple of str, optional
            Temporal subsetting (ISO-8601 strings).
        depth_idx : int or None
            Surface depth index (``0`` for the top level).

        Returns
        -------
        GriddedVelocityField
        """
        try:
            import xarray as xr
        except ImportError as exc:
            raise ImportError(
                "xarray (and netcdf4) are required for GriddedVelocityField. "
                "Install them with:  pip install xarray netcdf4"
            ) from exc

        logger.info("Opening dataset: %s", url)
        ds = xr.open_dataset(url)

        # Spatial / temporal subsetting
        sel: dict[str, Any] = {}
        if lon_range is not None:
            sel[lon_var] = slice(*lon_range)
        if lat_range is not None:
            sel[lat_var] = slice(*lat_range)
        if time_range is not None:
            sel[time_var] = slice(*time_range)

        if sel:
            ds = ds.sel(**sel)

        return cls.from_xarray(
            ds,
            u_var=u_var, v_var=v_var,
            lon_var=lon_var, lat_var=lat_var, time_var=time_var,
            depth_idx=depth_idx,
        )

    @classmethod
    def from_oscar(
        cls,
        lon_range: tuple[float, float] = (-80, -65),
        lat_range: tuple[float, float] = (25, 40),
        time_range: tuple[str, str] = ("2020-01-01", "2020-02-01"),
        erddap_url: str = (
            "https://coastwatch.pfeg.noaa.gov/erddap/griddap/"
            "jplOscar_LonPM180"
        ),
    ) -> GriddedVelocityField:
        """Download OSCAR surface-current data from NOAA CoastWatch ERDDAP.

        Uses the publicly accessible ERDDAP endpoint — **no authentication
        required**.  The dataset provides 1/3-degree, 5-day ocean surface
        currents derived from satellite altimetry, scatterometry, and SST.

        Parameters
        ----------
        lon_range : tuple of float
            Longitude range in degrees east (−180 to 180).
        lat_range : tuple of float
            Latitude range in degrees north.
        time_range : tuple of str
            Start and end dates as ISO-8601 strings (e.g. ``"2020-01-01"``).
        erddap_url : str
            Base ERDDAP *griddap* URL for the OSCAR dataset.  Override this
            if the dataset moves or you want to use a mirror.

        Returns
        -------
        GriddedVelocityField
            Ready-to-use velocity field backed by OSCAR data.

        Notes
        -----
        The OSCAR ERDDAP dataset ID used by default is
        ``jplOscar_LonPM180`` hosted at
        ``https://coastwatch.pfeg.noaa.gov/erddap/``.

        The download uses the ERDDAP *constraint expression* URL to subset
        server-side, so only the requested region/time window is
        transferred.

        Examples
        --------
        >>> from lgr.data import GriddedVelocityField
        >>> gvf = GriddedVelocityField.from_oscar(
        ...     lon_range=(-80, -65),
        ...     lat_range=(25, 40),
        ...     time_range=("2020-01-01", "2020-02-01"),
        ... )
        >>> print(gvf.domain)
        """
        try:
            import xarray as xr
        except ImportError as exc:
            raise ImportError(
                "xarray (and netcdf4) are required for OSCAR data download. "
                "Install them with:  pip install xarray netcdf4"
            ) from exc

        try:
            import requests
        except ImportError as exc:
            raise ImportError(
                "The 'requests' package is required to download OSCAR data. "
                "Install it with:  pip install requests"
            ) from exc
        from io import BytesIO

        t0, t1 = time_range
        lat0, lat1 = lat_range
        lon0, lon1 = lon_range

        # Build ERDDAP griddap constraint URL.
        # OSCAR variables: "um" (zonal) and "vm" (meridional).
        # Grid axes: [time][altitude][latitude][longitude].
        constraint = (
            f".nc?"
            f"um[({t0}):({t1})][(0.0)][({lat0}):({lat1})][({lon0}):({lon1})],"
            f"vm[({t0}):({t1})][(0.0)][({lat0}):({lat1})][({lon0}):({lon1})]"
        )
        url = erddap_url + constraint

        logger.info("Downloading OSCAR data from ERDDAP: %s", url)
        print(f"Downloading OSCAR data for "
              f"lon=[{lon0}, {lon1}], lat=[{lat0}, {lat1}], "
              f"time=[{t0}, {t1}] ...")

        # NOTE: xr.open_dataset() cannot directly handle ERDDAP griddap
        # constraint URLs because netCDF4's OPeNDAP client misparses the
        # '(value)' constraint notation.  Instead, download the binary data
        # via requests and open with the scipy engine (engine='scipy').
        # The default netcdf4 engine has a BytesIO axis-ordering bug where
        # .values returns axes in on-disk order rather than logical dim order.
        import time as _time

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=180)
                resp.raise_for_status()
                break
            except requests.exceptions.RequestException as exc:
                last_exc = exc
                wait = 5 * (attempt + 1)
                logger.warning(
                    "OSCAR download failed (attempt %d/3): %s — "
                    "retrying in %d s …", attempt + 1, exc, wait,
                )
                print(f"  Retry {attempt+1}/3 in {wait}s …", flush=True)
                _time.sleep(wait)
        else:
            raise type(last_exc)(
                f"OSCAR download failed after 3 attempts: {last_exc}"
            ) from last_exc

        ds = xr.open_dataset(BytesIO(resp.content), engine="scipy")

        logger.info(
            "OSCAR download complete — %d time steps, "
            "%d×%d spatial grid",
            ds.sizes.get("time", 0),
            ds.sizes.get("latitude", 0),
            ds.sizes.get("longitude", 0),
        )
        print(f"Downloaded {ds.sizes.get('time', '?')} time steps, "
              f"{ds.sizes.get('latitude', '?')}×"
              f"{ds.sizes.get('longitude', '?')} spatial grid")

        return cls.from_xarray(
            ds,
            u_var="um",
            v_var="vm",
            lon_var="longitude",
            lat_var="latitude",
            time_var="time",
            depth_idx=0,
            time_units="days since first record",
        )

    @classmethod
    def from_hycom(
        cls,
        lon_range: tuple[float, float] = (-80.0, -65.0),
        lat_range: tuple[float, float] = (25.0, 40.0),
        time_range: tuple[str, str] = ("2020-01-01", "2020-01-15"),
        dataset_url: str = "https://tds.hycom.org/thredds/dodsC/GLBy0.08/expt_93.0",
    ) -> "GriddedVelocityField":
        """Download real HYCOM GOFS 3.1 surface currents over OPeNDAP.

        No authentication required. GOFS 3.1 is the global 1/12-degree HYCOM
        + NCODA analysis, 3-hourly, from 2018 to present; earlier periods live
        under other ``expt_*`` aggregations on the same server.

        .. versionchanged:: 0.2
           This previously requested ``Hycom_sfc_3d`` from the NCEI ERDDAP
           server, which now returns 404 -- NCEI no longer publishes HYCOM
           under that identifier, so every call failed. It now reads the
           aggregation HYCOM itself serves.

        Two quirks of the source are handled here rather than left to the
        caller: the aggregation reports a non-standard time unit that breaks
        xarray's decoder (so times are decoded manually), and longitudes run
        0-360 (so they are remapped to -180-180 and sorted).

        Parameters
        ----------
        lon_range, lat_range : tuple of float
            Bounding box. Longitudes in the -180-180 convention.
        time_range : tuple of str
            ISO-8601 start and end dates.
        dataset_url : str
            OPeNDAP endpoint. Override to select a different experiment or a
            local NetCDF mirror.

        Returns
        -------
        GriddedVelocityField
        """

        try:
            import xarray as xr
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "xarray (and netcdf4) are required for HYCOM download. "
                "Install with:  pip install 'lgr[ocean]'"
            ) from exc

        logger.info(
            "Opening HYCOM at %s for lon=%s lat=%s time=%s",
            dataset_url, list(lon_range), list(lat_range), list(time_range),
        )
        # `decode_times=False`: the aggregation advertises a unit xarray
        # cannot parse, so the epoch is applied by hand below.
        dataset = xr.open_dataset(dataset_url, decode_times=False)

        units = str(dataset["time"].attrs.get("units", "hours since 2000-01-01"))
        epoch = np.datetime64(units.split("since")[-1].strip().split()[0])
        hours = dataset["time"].values.astype("float64")
        stamps = epoch + (hours * 3600.0).astype("timedelta64[s]")

        start, stop = (np.datetime64(str(value)[:10]) for value in time_range)
        in_window = (stamps >= start) & (stamps <= stop)
        if not np.any(in_window):
            raise ValueError(
                f"HYCOM aggregation covers {str(stamps[0])[:10]} to "
                f"{str(stamps[-1])[:10]}; requested {time_range} has no overlap"
            )

        # The aggregation stores longitude in 0-360.
        lon_lo, lon_hi = (value % 360.0 for value in lon_range)
        subset = dataset[["water_u", "water_v"]].isel(
            time=np.where(in_window)[0], depth=0,
        ).sel(lat=slice(min(lat_range), max(lat_range)),
              lon=slice(min(lon_lo, lon_hi), max(lon_lo, lon_hi)))

        lon_360 = subset["lon"].values
        lat = subset["lat"].values
        u_data = np.asarray(subset["water_u"].values, dtype=float)
        v_data = np.asarray(subset["water_v"].values, dtype=float)
        if u_data.size == 0:
            raise ValueError(f"HYCOM subset is empty for lon={lon_range}, lat={lat_range}")

        lon = ((lon_360 + 180.0) % 360.0) - 180.0
        order = np.argsort(lon)
        selected = stamps[in_window]
        time_days = (selected - selected[0]) / np.timedelta64(1, "D")

        logger.info(
            "HYCOM subset: %d times, %d x %d grid", time_days.size, lat.size, lon.size
        )
        return cls(
            lon=lon[order], lat=lat, time=np.asarray(time_days, dtype=float),
            u_data=u_data[:, :, order], v_data=v_data[:, :, order],
            time_units="days since first record",
            source="hycom_gofs31",
        )


    # ------------------------------------------------------------------
    # FlowBase interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return 2

    @property
    def lon(self) -> np.ndarray:
        """1-D longitude vector (degrees east), shape ``(Nx,)``."""
        return self._lon

    @property
    def lat(self) -> np.ndarray:
        """1-D latitude vector (degrees north), shape ``(Ny,)``."""
        return self._lat

    @property
    def time_days(self) -> np.ndarray:
        """1-D time vector (fractional days since first record), shape ``(Nt,)``."""
        return self._time

    @property
    def u_data(self) -> np.ndarray:
        """Raw zonal velocity array, shape ``(Nt, Ny, Nx)`` in m s⁻¹."""
        return self._u_interp.values

    @property
    def v_data(self) -> np.ndarray:
        """Raw meridional velocity array, shape ``(Nt, Ny, Nx)`` in m s⁻¹."""
        return self._v_interp.values

    @property
    def domain(self) -> dict[str, Any]:
        lon_range = [float(self._lon.min()), float(self._lon.max())]
        lat_range = [float(self._lat.min()), float(self._lat.max())]
        return {
            "domain": [lon_range, lat_range],
            "periodic": list(self._periodic),
            "lon": lon_range,
            "lat": lat_range,
            "time": [float(self._time.min()), float(self._time.max())],
        }

    def velocity(self, state: np.ndarray, t: float) -> np.ndarray:
        """Interpolate (u, v) at a given ``(lon, lat)`` and time *t*.

        Converts the raw gridded velocities (m s⁻¹) to degrees per day so
        that the output is consistent with positions stored in (lon°, lat°)
        and the time vector expressed in fractional days.

        The spherical-coordinate conversions are:

        .. math::

            \\dot{\\lambda} = \\frac{u \\cdot 86400}{R \\cos\\phi \\,(\\pi/180)}
            \\qquad
            \\dot{\\phi} = \\frac{v \\cdot 86400}{R \\,(\\pi/180)}

        where *R* = 6.371 × 10⁶ m is the mean Earth radius,
        λ is longitude (°) and φ is latitude (°).

        Parameters
        ----------
        state : np.ndarray
            Position ``[longitude, latitude]`` in degrees.
        t : float
            Time in fractional days since the first record.

        Returns
        -------
        np.ndarray
            Velocity ``[dlon/dt, dlat/dt]`` in **degrees per day**.
        """
        arr = np.asarray(state, dtype=float)
        single = arr.ndim == 1
        pts = arr[:, None] if single else arr                    # (2, n)
        lon, lat = pts[0], pts[1]
        query = np.column_stack([np.full(lon.shape, float(t)), lat, lon])
        u_ms = np.asarray(self._u_interp(query), dtype=float)
        v_ms = np.asarray(self._v_interp(query), dtype=float)

        dlon_dt, dlat_dt = self._to_degrees_per_day(u_ms, v_ms, lat)
        out = np.vstack([dlon_dt, dlat_dt])
        return out[:, 0] if single else out

    @staticmethod
    def _to_degrees_per_day(u_ms, v_ms, lat_deg):
        """m/s -> deg/day with the spherical scaling, elementwise."""

        metres_per_degree = 6.371e6 * np.pi / 180.0     # ~111 195 m/deg
        seconds_per_day = 86400.0
        cos_lat = np.cos(np.deg2rad(lat_deg))
        return (
            u_ms * seconds_per_day / (metres_per_degree * cos_lat),
            v_ms * seconds_per_day / metres_per_degree,
        )

    def gradient(self, state: np.ndarray, t: float) -> np.ndarray:
        """Velocity gradient of the interpolated field, in day⁻¹.

        Without this a gridded field cannot supply a variational reference,
        so a real-data benchmark had no ground truth to score against and
        could only ever be qualitative. The gradient is built once, lazily,
        by centred-differencing the gridded velocities and interpolating the
        result the same way the velocities themselves are interpolated.

        That is the gradient of a *consistent smooth representation* of the
        data, not the exact derivative of the linear interpolant (which is
        piecewise constant and discontinuous at cell edges). For a field
        resolved well below the grid scale the two agree; near the grid scale
        they do not, and that gap is a property of the data, not of the
        estimator being tested. Say so when reporting against it.

        Returns ``(2, 2)`` for a single point and ``(2, 2, n)`` for a batch,
        matching :class:`~lgr.flows.base.FlowBase`.
        """

        if getattr(self, "_gradient_interp", None) is None:
            self._build_gradient_interpolators()

        arr = np.asarray(state, dtype=float)
        single = arr.ndim == 1
        pts = arr[:, None] if single else arr
        lon, lat = pts[0], pts[1]
        query = np.column_stack([np.full(lon.shape, float(t)), lat, lon])

        # d(u, v) / d(lon, lat) in (m/s) per degree.
        du_dlon, du_dlat, dv_dlon, dv_dlat = (
            np.asarray(interp(query), dtype=float) for interp in self._gradient_interp
        )
        u_ms = np.asarray(self._u_interp(query), dtype=float)

        metres_per_degree = 6.371e6 * np.pi / 180.0
        seconds_per_day = 86400.0
        cos_lat = np.cos(np.deg2rad(lat))
        scale = seconds_per_day / metres_per_degree

        # d(lon_dot)/d(lon, lat): the latitude derivative also differentiates
        # the 1/cos(lat) metric factor, which is the term a naive conversion
        # drops.
        tan_lat = np.tan(np.deg2rad(lat))
        dlondot_dlon = scale * du_dlon / cos_lat
        dlondot_dlat = scale * (du_dlat / cos_lat
                                + u_ms * tan_lat * np.pi / 180.0 / cos_lat)
        dlatdot_dlon = scale * dv_dlon
        dlatdot_dlat = scale * dv_dlat

        out = np.empty((2, 2, lon.size), dtype=float)
        out[0, 0], out[0, 1] = dlondot_dlon, dlondot_dlat
        out[1, 0], out[1, 1] = dlatdot_dlon, dlatdot_dlat
        return out[:, :, 0] if single else out

    def _build_gradient_interpolators(self) -> None:
        """Centred-difference the gridded velocities once, then interpolate."""

        from scipy.interpolate import RegularGridInterpolator

        axes = (self._time, self._lat, self._lon)
        grids = []
        for data in (self._u_interp.values, self._v_interp.values):
            d_dlat = np.gradient(data, self._lat, axis=1)
            d_dlon = np.gradient(data, self._lon, axis=2)
            grids.extend([d_dlon, d_dlat])
        # Ordering: du/dlon, du/dlat, dv/dlon, dv/dlat
        self._gradient_interp = tuple(
            RegularGridInterpolator(axes, values, method="linear",
                                    bounds_error=False, fill_value=0.0)
            for values in grids
        )
