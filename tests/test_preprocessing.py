"""Tests for the lgr.preprocessing module."""

from __future__ import annotations

import numpy as np
import pytest

from lgr import (
    Particle,
    PseudoinverseRegression,
    generate_dataframe,
    compute_jacobians,
    compute_metrics,
)
from lgr.preprocessing import (
    remove_outlier_particles,
    smooth_trajectories,
    remove_stalled_particles,
    clip_to_domain,
    filter_jacobians_by_det,
    smooth_velocity_gradients,
    filter_displacement_coherence,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_particles(n: int = 20, n_times: int = 50, seed: int = 42):
    """Create simple 2-D particles on roughly straight-line trajectories."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 5, n_times)
    particles: list[Particle] = []
    for i in range(n):
        x0 = rng.uniform(0, 10, size=2)
        vel = rng.uniform(-0.5, 0.5, size=2)
        pos = x0[None, :] + vel[None, :] * t[:, None]
        pos += rng.normal(0, 0.01, size=pos.shape)
        particles.append(Particle(position=pos, time=t, index=i))
    return particles


def _make_pipeline_df(particles=None, k=5):
    """Build a DataFrame through the Jacobian stage."""
    if particles is None:
        particles = _make_particles()
    df = generate_dataframe(particles, k)
    compute_jacobians(df, kernel=PseudoinverseRegression())
    return df


# ======================================================================
# Pre-regression tests
# ======================================================================

class TestRemoveOutlierParticles:
    def test_removes_high_speed(self):
        particles = _make_particles(20)
        # Inject one outlier with a huge jump
        bad = particles[5].position.copy()
        bad[25] += 1000.0
        particles[5] = Particle(
            position=bad, time=particles[5].time, index=5
        )
        cleaned = remove_outlier_particles(particles, max_speed=50.0)
        assert len(cleaned) < len(particles)
        assert all(p.index != 5 for p in cleaned)

    def test_removes_high_displacement(self):
        particles = _make_particles(10)
        # Add one that travels extremely far
        t = particles[0].time
        pos = np.column_stack([t * 100, t * 100])
        particles.append(Particle(position=pos, time=t, index=99))
        cleaned = remove_outlier_particles(particles, max_displacement=80)
        assert len(cleaned) < len(particles)

    def test_iqr_fence(self):
        particles = _make_particles(30)
        # The IQR fence should keep most and remove outliers
        cleaned = remove_outlier_particles(particles, iqr_factor=1.5)
        assert len(cleaned) <= len(particles)

    def test_empty_input(self):
        assert remove_outlier_particles([]) == []


class TestSmoothTrajectories:
    def test_savgol_reduces_noise(self):
        particles = _make_particles(5)
        smoothed = smooth_trajectories(particles, method="savgol",
                                        window_length=7, polyorder=2)
        assert len(smoothed) == len(particles)
        # Smoothed trajectory should have less high-freq noise
        orig_diff = np.diff(particles[0].position, axis=0)
        sm_diff = np.diff(smoothed[0].position, axis=0)
        assert np.std(sm_diff) <= np.std(orig_diff) + 1e-10

    def test_moving_average(self):
        particles = _make_particles(5)
        smoothed = smooth_trajectories(particles, method="moving_average",
                                        window_length=5)
        assert len(smoothed) == len(particles)

    def test_short_trajectory_unchanged(self):
        t = np.array([0.0, 1.0, 2.0])
        pos = np.array([[0, 0], [1, 1], [2, 2]], dtype=float)
        p = Particle(position=pos, time=t, index=0)
        smoothed = smooth_trajectories([p], window_length=7)
        np.testing.assert_array_equal(smoothed[0].position, pos)

    def test_bad_method_raises(self):
        with pytest.raises(ValueError, match="Unknown"):
            smooth_trajectories(_make_particles(2), method="fft")


class TestRemoveStalledParticles:
    def test_removes_stationary(self):
        t = np.linspace(0, 5, 50)
        # Stationary particle
        pos_still = np.column_stack([np.ones(50), np.ones(50)])
        # Moving particle
        pos_move = np.column_stack([t, t * 0.5])
        particles = [
            Particle(position=pos_still, time=t, index=0),
            Particle(position=pos_move, time=t, index=1),
        ]
        cleaned = remove_stalled_particles(particles, min_displacement=0.1)
        assert len(cleaned) == 1
        assert cleaned[0].index == 1


class TestClipToDomain:
    def test_nan_fill(self):
        t = np.linspace(0, 5, 50)
        pos = np.column_stack([np.linspace(-1, 11, 50),
                               np.linspace(0, 5, 50)])
        p = Particle(position=pos, time=t, index=0)
        clipped = clip_to_domain([p], bounds=[(0, 10), (0, 5)])
        # Points outside [0,10] in x should be NaN
        assert np.any(np.isnan(clipped[0].position))
        # Points inside should be preserved
        inside = (pos[:, 0] >= 0) & (pos[:, 0] <= 10)
        np.testing.assert_array_equal(
            clipped[0].position[inside], pos[inside]
        )

    def test_drop_mode(self):
        t = np.linspace(0, 5, 50)
        # One particle inside, one outside
        p_in = Particle(
            position=np.column_stack([np.ones(50) * 5, np.ones(50) * 5]),
            time=t, index=0,
        )
        p_out = Particle(
            position=np.column_stack([np.linspace(-5, 15, 50),
                                      np.ones(50) * 5]),
            time=t, index=1,
        )
        clipped = clip_to_domain([p_in, p_out], bounds=[(0, 10), (0, 10)],
                                  drop=True)
        assert len(clipped) == 1
        assert clipped[0].index == 0


# ======================================================================
# Post-regression tests
# ======================================================================

class TestFilterJacobiansByDet:
    def test_rejects_negative_det(self):
        df = _make_pipeline_df()
        # Inject a reflection: det(F) < 0
        F = df.iloc[0]["relF"]
        # Swap rows to make det negative
        F[:, :, 0] = np.array([[-1, 0], [0, 1]])
        n = filter_jacobians_by_det(df, min_det=0.0)
        assert n >= 1
        assert np.all(np.isnan(df.iloc[0]["relF"][:, :, 0]))

    def test_compressibility_filter(self):
        df = _make_pipeline_df()
        # Inject a huge dilation
        df.iloc[0]["relF"][:, :, 1] = np.eye(2) * 5.0
        n = filter_jacobians_by_det(df, max_abs_det_deviation=0.5)
        assert n >= 1


class TestSmoothVelocityGradients:
    def test_ema_runs(self):
        df = _make_pipeline_df()
        L_before = df.iloc[2]["L"].copy()
        smooth_velocity_gradients(df, method="ema", alpha=0.5)
        L_after = df.iloc[2]["L"]
        # Should have changed (unless all NaN)
        if not np.all(np.isnan(L_before)):
            assert not np.allclose(L_before, L_after, equal_nan=True)

    def test_boxcar_runs(self):
        df = _make_pipeline_df()
        smooth_velocity_gradients(df, method="boxcar", window=3)
        # Just check it doesn't crash and L is still present
        assert df.iloc[2]["L"] is not None

    def test_bad_method_raises(self):
        df = _make_pipeline_df()
        with pytest.raises(ValueError, match="Unknown"):
            smooth_velocity_gradients(df, method="fft")


class TestFilterDisplacementCoherence:
    def test_rejects_incoherent(self):
        particles = _make_particles(20)
        # Create one particle that jumps wildly at step 10
        bad_pos = particles[3].position.copy()
        bad_pos[10] += 500.0
        particles[3] = Particle(
            position=bad_pos, time=particles[3].time, index=3,
        )
        df = _make_pipeline_df(particles)
        n = filter_displacement_coherence(df, threshold=3.0)
        # Should have rejected at least the jump step
        assert n >= 1
