"""The ``periodic`` option of ``compose_deformation``: minimum-image neighbours.

A periodic flow carries every image of a tracer along the same trajectory,
shifted by a constant, so composing on a cloud whose members have been moved
to other images must give the same deformation as composing on the original
cloud -- and a box much larger than the cloud must reduce to the unwrapped
search.
"""

import numpy as np

from lgr.flows import ABCFlow
from lgr.flows.integration import compose_deformation, integrate_particles

L = 2.0 * np.pi


def _abc_cloud(n=3000, horizon=0.5, seed=3):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, L, size=(n, 3))
    times = np.linspace(0.0, horizon, 6)
    run = integrate_particles(ABCFlow(), x0, times, with_variational=False)
    return run.positions, times, rng


def test_images_of_the_cloud_compose_identically():
    pos, times, rng = _abc_cloud()
    shift = L * rng.integers(-2, 3, size=(pos.shape[0], 1, 3))
    images = pos + shift                    # exact: the flow is 2pi-periodic
    a = compose_deformation(pos, times, k_neighbors=20, periodic=L)
    b = compose_deformation(images, times, k_neighbors=20, periodic=L)
    np.testing.assert_allclose(b.F, a.F, rtol=1e-9, atol=1e-12)


def test_periodic_changes_only_face_neighbourhoods():
    pos, times, _ = _abc_cloud()
    plain = compose_deformation(pos, times, k_neighbors=20)
    wrapped = compose_deformation(pos, times, k_neighbors=20, periodic=L)
    diff = np.linalg.norm(wrapped.F - plain.F, axis=(1, 2))
    # Neighbours are rebuilt every interval, so "interior" must hold along
    # the whole trajectory: at 3000 tracers the 20-neighbour radius is about
    # 1.2, and a tracer that stays 1.6 from every face sees the same
    # neighbours either way.
    interior = np.all((pos > 1.6) & (pos < L - 1.6), axis=(1, 2))
    assert interior.sum() > 100
    assert diff[interior].max() < 1e-9
    # Near a face the images supply closer neighbours than the unwrapped
    # search can see, so some fits must change.
    assert diff[~interior].max() > 1e-6


def test_large_box_reduces_to_unwrapped_search():
    pos, times, _ = _abc_cloud()
    plain = compose_deformation(pos, times, k_neighbors=20)
    huge = compose_deformation(pos, times, k_neighbors=20, periodic=1e6)
    np.testing.assert_allclose(huge.F, plain.F, rtol=1e-12, atol=1e-14)


def test_bad_box_rejected():
    pos, times, _ = _abc_cloud(n=30, horizon=0.1)
    try:
        compose_deformation(pos, times, k_neighbors=5, periodic=-1.0)
    except ValueError:
        return
    raise AssertionError("a non-positive box length must be rejected")
