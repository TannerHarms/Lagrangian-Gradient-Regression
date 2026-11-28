"""Tests for DataFrame construction from particle observations."""

from __future__ import annotations

import numpy as np

from lgr.core.dataframe import generate_dataframe
from lgr.core.particle import Particle


def test_generate_dataframe_does_not_fabricate_missing_observations():
    """Particles should only be in-frame at times they were actually sampled."""
    p0 = Particle(
        position=np.array([[0.0, 0.0], [2.0, 0.0]]),
        time=np.array([0.0, 2.0]),
        index=0,
    )
    p1 = Particle(
        position=np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]),
        time=np.array([0.0, 1.0, 2.0]),
        index=1,
    )

    df = generate_dataframe([p0, p1], k_neighbours=1)

    mid = df[df["time"] == 1.0].iloc[0]
    assert mid["inframe"][0] == 0
    assert mid["valid"][0] == 0
    assert np.all(np.isnan(mid["positions"][0]))
    np.testing.assert_allclose(mid["positions"][1], [1.0, 1.0])


def test_generate_dataframe_valid_requires_next_observation():
    """A particle is valid only when it also has the next global time sample."""
    p0 = Particle(
        position=np.array([[0.0, 0.0], [2.0, 0.0]]),
        time=np.array([0.0, 2.0]),
        index=0,
    )
    p1 = Particle(
        position=np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]),
        time=np.array([0.0, 1.0, 2.0]),
        index=1,
    )

    df = generate_dataframe([p0, p1], k_neighbours=1)

    first = df[df["time"] == 0.0].iloc[0]
    assert first["inframe"][0] == 1
    assert first["valid"][0] == 0
    assert first["inframe"][1] == 1
    assert first["valid"][1] == 1
