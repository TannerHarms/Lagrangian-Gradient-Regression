"""GLAD: real drifter trajectories, dense enough to fit a local model to.

Figures 11 to 16 measure the method against a *known* velocity field, because
that is the only way to score an error. This module supplies the other half:
observed trajectories, where there is no reference and never will be.

The Grand LAgrangian Deployment (CARTHE, 2012) released 297 CODE-type GPS
drifters in the northern Gulf of Mexico near DeSoto Canyon, most as triplets
separated by roughly 100 m at launch, specifically to resolve multi-scale
near-surface dispersion. Positions are low-pass filtered at a one-hour cutoff
and interpolated to uniform 15-minute intervals.

Why this dataset rather than the Global Drifter Program: measured on the GDP
archive, the median nearest-neighbour separation is 160 to 270 km and the
tightest cluster at any instant is 8 to 10 drifters -- not enough to fill a
single `k = 20` neighbourhood, let alone a field. GLAD delivers 290 concurrent
drifters at a 14 km neighbourhood radius with sub-kilometre nearest
neighbours, which figure 13's requirement (17.8 km at first order) says is
enough.

What it cannot do is score an error, so anything built on it reports held-out
prediction and posterior uncertainty instead of accuracy.

Source
------
GRIIDC ``R1.x134.073:0004``, doi:10.7266/N7VD6WC8. Distributed as a single
155 MB ASCII file inside a zip. The archive is repackaged on download, so its
SHA-256 does not match the published one; every member's CRC does, which is
the integrity check that transfers.
"""

from __future__ import annotations

import io
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: GRIIDC dataset id behind doi:10.7266/N7VD6WC8. The download endpoint is
#: `/download/dataset/{id}`; the `/download/{id}` sibling returns a JSON
#: descriptor (size, checksum, whether guest access is allowed) rather than
#: bytes, which is worth knowing before assuming a 404 means unavailable.
GLAD_DATASET_ID = 1040
GLAD_DOI = "10.7266/N7VD6WC8"
GLAD_URL = f"https://data.griidc.org/download/dataset/{GLAD_DATASET_ID}"
GLAD_MEMBER = "GLAD_15min_filtered.dat"

#: Nominal sampling interval, in days. The file is interpolated to a uniform
#: grid, but individual records carry sub-second drift, so times are snapped
#: to this before being matched across drifters.
GLAD_STEP_DAYS = 15.0 / (24.0 * 60.0)


@dataclass(frozen=True)
class DrifterSet:
    """Trajectories on a shared time grid, with the gaps left as gaps.

    ``positions`` is ``(n_drifters, n_times, 2)`` in ``(lon, lat)`` degrees,
    NaN wherever a drifter was not reporting -- which is most of the array
    most of the time, since drifters are deployed and lost continuously. Any
    consumer must mask rather than assume.
    """

    ids: np.ndarray            # (n_drifters,) str
    times: np.ndarray          # (n_times,) datetime64[s]
    positions: np.ndarray      # (n_drifters, n_times, 2), lon/lat degrees
    position_error_m: np.ndarray   # (n_drifters, n_times)
    velocity: np.ndarray       # (n_drifters, n_times, 2), u/v m/s
    velocity_error_ms: np.ndarray  # (n_drifters, n_times)

    def concurrent(self) -> np.ndarray:
        """Number of drifters reporting at each time."""

        return np.isfinite(self.positions[:, :, 0]).sum(axis=0)

    def window(self, start, stop) -> "DrifterSet":
        """Restrict to a time window, keeping only drifters present in it."""

        keep_t = (self.times >= np.datetime64(start)) & (self.times <= np.datetime64(stop))
        positions = self.positions[:, keep_t]
        keep_d = np.isfinite(positions[:, :, 0]).any(axis=1)
        return DrifterSet(
            ids=self.ids[keep_d], times=self.times[keep_t],
            positions=positions[keep_d],
            position_error_m=self.position_error_m[keep_d][:, keep_t],
            velocity=self.velocity[keep_d][:, keep_t],
            velocity_error_ms=self.velocity_error_ms[keep_d][:, keep_t],
        )

    def complete(self) -> np.ndarray:
        """Mask of drifters reporting at *every* time in this set.

        Composition needs an unbroken trajectory: a drifter missing one frame
        cannot contribute a step Jacobian there, and silently interpolating
        across the gap would invent the displacement the method is trying to
        measure.
        """

        return np.isfinite(self.positions[:, :, 0]).all(axis=1)


def download_glad(cache_dir: str | Path = "artifacts/drifters",
                  *, refresh: bool = False) -> Path:
    """Fetch the GLAD archive, once."""

    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "GLAD_R1.x134.073.0004.zip"
    if archive.exists() and not refresh:
        return archive

    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:                                     # pragma: no cover
        context = ssl.create_default_context()
    request = urllib.request.Request(
        GLAD_URL, headers={"User-Agent": "Mozilla/5.0 (research; lgr)"})
    with urllib.request.urlopen(request, context=context) as response, \
            archive.open("wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)

    with zipfile.ZipFile(archive) as bundle:
        broken = bundle.testzip()
    if broken is not None:                                  # pragma: no cover
        archive.unlink()
        raise OSError(f"GLAD archive failed its CRC check at {broken}")
    return archive


def load_glad(cache_dir: str | Path = "artifacts/drifters",
              *, refresh: bool = False) -> DrifterSet:
    """Parse GLAD onto a shared 15-minute grid, cached as NPZ.

    The ASCII file is 1.6 million records and takes a minute or two to parse,
    so the gridded form is cached beside it.
    """

    directory = Path(cache_dir)
    cache = directory / "glad_gridded.npz"
    if cache.exists() and not refresh:
        with np.load(cache, allow_pickle=False) as stored:
            return DrifterSet(
                ids=stored["ids"].astype(str),
                times=stored["times"].astype("datetime64[s]"),
                positions=stored["positions"],
                position_error_m=stored["position_error_m"],
                velocity=stored["velocity"],
                velocity_error_ms=stored["velocity_error_ms"],
            )

    archive = download_glad(directory, refresh=refresh)
    ids: list[str] = []
    slots: list[int] = []
    values: list[tuple[float, float, float, float, float, float]] = []
    with zipfile.ZipFile(archive) as bundle, bundle.open(GLAD_MEMBER) as handle:
        for line in io.TextIOWrapper(handle, "utf-8", errors="replace"):
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 9:
                continue
            stamp = np.datetime64(f"{parts[1]}T{parts[2][:8]}", "s")
            # Snap to the 15-minute grid: records carry sub-second drift, so
            # exact matching would fragment a synchronous array into
            # singletons.
            minute = stamp.astype("datetime64[m]").astype(np.int64)
            slots.append(int(round(minute / 15.0)) * 15)
            ids.append(parts[0])
            values.append((float(parts[4]), float(parts[3]), float(parts[5]),
                           float(parts[6]), float(parts[7]), float(parts[8])))

    id_array = np.asarray(ids)
    slot_array = np.asarray(slots, dtype=np.int64)
    table = np.asarray(values, dtype=float)

    unique_ids, drifter_index = np.unique(id_array, return_inverse=True)
    unique_slots, time_index = np.unique(slot_array, return_inverse=True)
    shape = (unique_ids.size, unique_slots.size)

    positions = np.full(shape + (2,), np.nan)
    position_error = np.full(shape, np.nan)
    velocity = np.full(shape + (2,), np.nan)
    velocity_error = np.full(shape, np.nan)
    positions[drifter_index, time_index] = table[:, 0:2]
    position_error[drifter_index, time_index] = table[:, 2]
    velocity[drifter_index, time_index] = table[:, 3:5]
    velocity_error[drifter_index, time_index] = table[:, 5]

    times = unique_slots.astype("datetime64[m]").astype("datetime64[s]")
    np.savez_compressed(
        cache, ids=unique_ids, times=times.astype(np.int64),
        positions=positions, position_error_m=position_error,
        velocity=velocity, velocity_error_ms=velocity_error,
    )
    return DrifterSet(ids=unique_ids, times=times, positions=positions,
                      position_error_m=position_error, velocity=velocity,
                      velocity_error_ms=velocity_error)


__all__ = ["DrifterSet", "GLAD_DOI", "GLAD_URL", "download_glad", "load_glad"]
