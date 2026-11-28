"""Tests for lgr.core.particle.Particle."""

import numpy as np
import pytest

from lgr.core.particle import Particle


class TestParticleConstruction:
    def test_basic_creation(self):
        p = Particle(position=[[0, 0], [1, 1]], time=[0.0, 0.1], index=0)
        assert p.dim == 2
        assert p.n_times == 2
        assert p.index == 0

    def test_single_snapshot(self):
        p = Particle(position=[1.0, 2.0], time=0.0)
        assert p.dim == 2
        assert p.n_times == 1

    def test_with_velocity(self):
        p = Particle(
            position=[[0, 0], [1, 1]],
            time=[0.0, 0.1],
            velocity=[[1, 1], [1, 1]],
        )
        assert p.velocity is not None
        assert p.velocity.shape == (2, 2)

    def test_mismatched_shapes_raise(self):
        with pytest.raises(ValueError, match="snapshots"):
            Particle(position=[[0, 0], [1, 1]], time=[0.0])

    def test_default_index(self):
        p = Particle(position=[0, 0], time=0.0)
        assert p.index == -1

    def test_repr(self):
        p = Particle(position=[[0, 0]], time=[0.0], index=5)
        assert "Particle" in repr(p)
        assert "index=5" in repr(p)


class TestParticleUpdate:
    def test_append_single(self):
        p = Particle(position=[[0, 0]], time=[0.0], index=0)
        p.update(position=[1, 1], time=0.1)
        assert p.n_times == 2

    def test_append_multiple(self):
        p = Particle(position=[[0, 0]], time=[0.0])
        p.update(position=[[1, 1], [2, 2]], time=[0.1, 0.2])
        assert p.n_times == 3

    def test_dimension_mismatch_raises(self):
        p = Particle(position=[[0, 0]], time=[0.0])
        with pytest.raises(ValueError, match="dimension"):
            p.update(position=[1, 1, 1], time=0.1)

    def test_len(self):
        p = Particle(position=[[0, 0], [1, 1]], time=[0.0, 0.1])
        assert len(p) == 2
