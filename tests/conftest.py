"""Shared pytest fixtures and the fast/slow split for the LGR test suite.

Most of this suite is unit-scale and runs in milliseconds. A minority rebuilds
figures, executes notebooks end to end, or integrates thousands of tracers
through an interpolated ocean, and that minority was 90% of the wall clock --
a full run reached 48 minutes, which is long enough that it stops being run.

So `slow` is opt-in. A plain ``pytest`` gives the quick tests; ``--runslow``
(or ``LGR_SLOW_TESTS=1``) adds the rest. Nothing is deleted and nothing is
silently skipped: the summary line says how many were held back and how to get
them.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from lgr.core.particle import Particle
from lgr.flows.gyre import DoubleGyre


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--runslow", action="store_true", default=False,
        help="also run tests marked `slow`: figure rebuilds, notebooks, and "
             "the measured-ocean sweeps.",
    )


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: rebuilds a figure, runs a notebook, or integrates a large "
        "tracer set. Opt in with --runslow or LGR_SLOW_TESTS=1.",
    )


def _slow_enabled(config) -> bool:
    return bool(config.getoption("--runslow")
                or os.environ.get("LGR_SLOW_TESTS") == "1")


def pytest_collection_modifyitems(config, items) -> None:
    if _slow_enabled(config):
        return
    skip = pytest.mark.skip(reason="slow; run with --runslow or LGR_SLOW_TESTS=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """Say what was held back, so a fast run cannot be mistaken for a full one."""

    if _slow_enabled(config):
        return
    held = sum(1 for report in terminalreporter.stats.get("skipped", [])
               if "--runslow" in str(getattr(report, "longrepr", "")))
    if held:
        terminalreporter.write_line(
            f"{held} slow tests were not run (figure rebuilds, notebooks, "
            f"ocean sweeps). Run them with: pytest --runslow",
            yellow=True,
        )


@pytest.fixture
def simple_particles_2d() -> list[Particle]:
    """Five 2-D particles with 10 time steps on a unit square."""
    rng = np.random.default_rng(42)
    t_vec = np.linspace(0, 1, 10)
    particles = []
    for i in range(5):
        pos = rng.uniform(0, 1, size=(10, 2))
        # Make trajectories smooth-ish (cumulative sum)
        pos = np.cumsum(pos * 0.05, axis=0) + rng.uniform(0, 1, size=(1, 2))
        particles.append(Particle(position=pos, time=t_vec, index=i))
    return particles


@pytest.fixture
def double_gyre() -> DoubleGyre:
    """A DoubleGyre flow instance with default parameters."""
    return DoubleGyre()


@pytest.fixture
def gyre_particles(double_gyre: DoubleGyre) -> tuple[list[Particle], np.ndarray]:
    """Particles integrated in the double gyre flow.

    Returns a tuple of (particle_list, time_vector).
    """
    rng = np.random.default_rng(0)
    n = 20
    ics = np.column_stack([
        rng.uniform(0.1, 1.9, n),
        rng.uniform(0.1, 0.9, n),
    ])
    t_vec = np.linspace(0, 2, 50)
    states = double_gyre.integrate_trajectories(ics, t_vec)

    particles = []
    for i in range(n):
        particles.append(Particle(position=states[i], time=t_vec, index=i))

    return particles, t_vec
