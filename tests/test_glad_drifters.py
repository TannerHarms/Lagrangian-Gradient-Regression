"""Real drifter trajectories, and whether they are dense enough to fit.

Figures 11 to 16 score the method against a known field. GLAD is the other
half: observations, where no reference exists. These tests check the two
things that decide whether the dataset can carry that role at all -- that the
array is dense enough for a local fit, and that gaps are preserved as gaps
rather than interpolated into invented displacements.

Skips unless the archive has been fetched. It is a 155 MB one-time download
and a fresh clone should not fail for never having run it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lgr.data.glad import GLAD_STEP_DAYS, load_glad

_CACHE = Path("artifacts/drifters")
_AVAILABLE = (_CACHE / "glad_gridded.npz").exists() or any(_CACHE.glob("GLAD_*.zip"))

needs_glad = pytest.mark.skipif(
    not _AVAILABLE,
    reason="needs the GLAD archive; run lgr.data.glad.download_glad() once",
)


@pytest.fixture(scope="module")
def glad():
    return load_glad()


@needs_glad
def test_glad_is_the_deployment_it_claims_to_be(glad) -> None:
    """297 drifters, 15-minute grid, DeSoto Canyon, Jul-Oct 2012."""

    assert glad.ids.size == 297
    assert str(glad.times[0]).startswith("2012-07")
    assert str(glad.times[-1]).startswith("2012-10")

    step = np.diff(glad.times.astype("datetime64[s]").astype(np.int64))
    assert np.median(step) == pytest.approx(GLAD_STEP_DAYS * 86400.0, rel=1e-6)

    # Launched near DeSoto Canyon, but the array spreads across the whole
    # basin over three months -- measured extent is 95.1W to 82.2W and
    # 22.1N to 30.1N, so bound the *Gulf*, not the launch box.
    lon = glad.positions[..., 0]
    lat = glad.positions[..., 1]
    assert -98.0 < np.nanmin(lon) and np.nanmax(lon) < -80.0
    assert 21.0 < np.nanmin(lat) and np.nanmax(lat) < 31.0

    # The launch box itself is small and is the reason the array starts dense.
    first = [np.flatnonzero(np.isfinite(row))[0] for row in lon]
    launch_lon = np.array([row[i] for row, i in zip(lon, first)])
    launch_lat = np.array([row[i] for row, i in zip(lat, first)])
    assert launch_lon.max() - launch_lon.min() < 4.0
    assert launch_lat.max() - launch_lat.min() < 3.0


@needs_glad
def test_the_array_is_dense_enough_for_a_local_fit(glad) -> None:
    """The question that decides whether this dataset is usable at all.

    fig13 puts the first-order requirement at a neighbourhood radius of about
    18 km. The Global Drifter Program cannot meet it -- measured median
    nearest-neighbour separation 160 to 270 km, tightest cluster 8 to 10
    drifters. GLAD has to, or there is no observational half to this work.
    """

    from scipy.spatial import cKDTree

    concurrent = glad.concurrent()
    assert concurrent.max() >= 200, "GLAD should have hundreds of drifters at once"

    index = int(np.argmax(concurrent))
    points = glad.positions[:, index, :]
    points = points[np.isfinite(points[:, 0])]
    mean_lat = float(np.mean(points[:, 1]))
    local = np.column_stack([points[:, 0] * 111.195 * np.cos(np.deg2rad(mean_lat)),
                             points[:, 1] * 111.195])
    distances = cKDTree(local).query(local, k=21)[0]

    radius = float(np.median(distances[:, -1]))
    nearest = float(np.median(distances[:, 1]))
    assert radius < 18.0, (
        f"neighbourhood radius {radius:.1f} km at k=20 exceeds the first-order "
        "requirement; the array is too sparse to fit"
    )
    # Launched as triplets ~100 m apart, so the nearest neighbour is sub-km.
    assert nearest < 2.0


@needs_glad
def test_gaps_are_gaps(glad) -> None:
    """Missing records must stay missing.

    Drifters are deployed and lost continuously, so most of the array is
    absent at any time. Filling those with anything -- zeros, interpolation,
    last-known position -- would manufacture exactly the displacement the
    method exists to measure.
    """

    assert np.isnan(glad.positions).any(), "a gapless GLAD would mean gaps were filled"

    # Every finite position carries a finite error, and vice versa: a position
    # without its uncertainty is not usable for a GP that reports one.
    finite_position = np.isfinite(glad.positions[..., 0])
    finite_error = np.isfinite(glad.position_error_m)
    assert np.array_equal(finite_position, finite_error)


@needs_glad
def test_a_window_yields_unbroken_trajectories(glad) -> None:
    """Composition needs drifters present at *every* step of the window."""

    window = glad.window("2012-07-30", "2012-08-02")
    complete = window.complete()

    assert complete.sum() >= 150, (
        f"only {complete.sum()} unbroken trajectories in a 3-day window; "
        "composition would have little to work with"
    )
    kept = window.positions[complete]
    assert np.all(np.isfinite(kept)), "complete() admitted a trajectory with a gap"


@needs_glad
def test_reported_errors_are_instrument_scale(glad) -> None:
    """The uncertainty the GP figure will sit alongside."""

    position_error = glad.position_error_m[np.isfinite(glad.position_error_m)]
    velocity_error = glad.velocity_error_ms[np.isfinite(glad.velocity_error_ms)]

    # GPS drifters: tens of metres, not kilometres.
    assert np.median(position_error) < 50.0
    assert np.median(velocity_error) < 0.2
