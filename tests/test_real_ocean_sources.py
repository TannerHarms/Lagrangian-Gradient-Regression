"""Live checks for the real ocean data sources.

Skipped unless ``LGR_NETWORK_TESTS=1``. Network tests that run by default make
a suite fail for reasons that have nothing to do with the code, but a data
source that is never exercised silently rots -- which is exactly what happened
to :meth:`GriddedVelocityField.from_hycom`, whose NCEI endpoint had gone 404
without anything noticing.

Run them deliberately::

    LGR_NETWORK_TESTS=1 pytest tests/test_real_ocean_sources.py -v
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("LGR_NETWORK_TESTS") != "1",
    reason="set LGR_NETWORK_TESTS=1 to exercise the live data sources",
)


def test_hycom_endpoint_serves_gulf_stream_currents() -> None:
    """GOFS 3.1 over OPeNDAP, subset to a Gulf Stream box."""

    from lgr.data import GriddedVelocityField

    field = GriddedVelocityField.from_hycom(
        lon_range=(-76.0, -68.0), lat_range=(33.0, 40.0),
        time_range=("2020-01-01", "2020-01-08"),
    )

    assert field.lon.size > 50 and field.lat.size > 50
    assert field.time_days.size > 10
    assert -76.5 < field.lon.min() < -75.0
    assert field.lat.max() <= 40.5

    # A real Gulf Stream core runs 1-2 m/s. Degrees per day -> m/s.
    speed = np.linalg.norm(field.velocity(np.array([-73.0, 36.5]), 1.0))
    metres_per_second = speed * 111.195 / 86.4
    assert 0.1 < metres_per_second < 4.0

    gradient = field.gradient(np.array([-73.0, 36.5]), 1.0)
    assert gradient.shape == (2, 2)
    assert np.all(np.isfinite(gradient))


def test_hycom_rejects_a_window_outside_the_aggregation() -> None:
    from lgr.data import GriddedVelocityField

    with pytest.raises(ValueError, match="no overlap"):
        GriddedVelocityField.from_hycom(
            lon_range=(-76.0, -70.0), lat_range=(33.0, 38.0),
            time_range=("1990-01-01", "1990-01-05"),
        )


def test_gdp_drifters_are_fetchable_and_sparse() -> None:
    """Real drifters, and the sparsity that defines the problem.

    The North Atlantic in a month yields a few dozen drifters over thousands
    of kilometres. That is the regime the paper is about, and it is why the
    neighbourhood cannot be made small.
    """

    from lgr.data import ERDDAPDrifterSource

    particles = ERDDAPDrifterSource().fetch_particles(
        lon_range=(-80, -40), lat_range=(25, 50),
        time_range=("2020-01-01", "2020-02-01"), max_drifters=200,
    )

    assert len(particles) > 5
    assert all(p.dim == 2 for p in particles)
    assert all(p.n_times > 2 for p in particles)

    longitudes = np.concatenate([p.position[:, 0] for p in particles])
    latitudes = np.concatenate([p.position[:, 1] for p in particles])
    assert -85 < longitudes.min() and longitudes.max() < -35
    assert 20 < latitudes.min() and latitudes.max() < 55


def test_lgr_runs_end_to_end_on_real_hycom() -> None:
    """The whole pipeline on measured currents, at a defensible horizon.

    The horizon matters: HYCOM resolves ~7 km structure, so a neighbourhood
    much larger than that spans several independent features and no polynomial
    order can help. See `docs/code_review_2026-07-30.md` for the density sweep
    that quantifies it.
    """

    from lgr.data import GriddedVelocityField
    from lgr.flows.integration import (
        compose_deformation, integrate_particles, relative_F_error,
    )

    field = GriddedVelocityField.from_hycom(
        lon_range=(-74.0, -71.0), lat_range=(35.0, 38.0),
        time_range=("2020-01-01", "2020-01-04"),
    )
    rng = np.random.default_rng(0)
    x0 = np.column_stack([rng.uniform(-73.5, -71.5, 800),
                          rng.uniform(35.5, 37.5, 800)])
    times = np.linspace(0.0, 1.0, 25)
    result = integrate_particles(field, x0, times, with_variational=True)

    errors = {}
    for order in (1, 4):
        composed = compose_deformation(result.positions, result.times,
                                       order=order, k_neighbors=20)
        error = relative_F_error(composed.F, result.reference_F)
        ok = composed.valid & np.isfinite(error)
        assert ok.mean() > 0.9
        errors[order] = float(np.median(error[ok]))

    # Higher order still helps on measured currents -- by a few fold, not the
    # orders of magnitude a smooth analytic field gives.
    assert errors[4] < errors[1]
