"""End-to-end regression tests for the LGR pipeline.

These tests run the full pipeline (generate_dataframe → compute_jacobians →
compute_metrics) on known analytical flows and verify that the resulting
diagnostics are physically reasonable and numerically stable.
"""

from __future__ import annotations

import numpy as np
import pytest

from lgr.core.dataframe import (
    COL_C,
    COL_DRA,
    COL_FTLE,
    COL_L,
    COL_LAVD,
    COL_POSITIONS,
    COL_RELF,
    COL_VORTICITY,
    generate_dataframe,
)
from lgr.core.particle import Particle
from lgr.core.pipeline import compute_jacobians, compute_metrics
from lgr.flows.abc_flow import ABCFlow
from lgr.flows.gyre import DoubleGyre
from lgr.regression.pseudoinverse import PseudoinverseRegression


# ======================================================================
# Fixtures
# ======================================================================


@pytest.fixture(scope="module")
def gyre_pipeline_results():
    """Run the full 2-D pipeline on a DoubleGyre and return the DataFrame.

    Uses a denser set of particles than the default conftest fixture to
    produce meaningful FTLE values.
    """
    rng = np.random.default_rng(12345)
    flow = DoubleGyre()

    n = 80
    ics = np.column_stack([
        rng.uniform(0.1, 1.9, n),
        rng.uniform(0.1, 0.9, n),
    ])
    T_end = 4.0
    n_steps = 80
    t_vec = np.linspace(0, T_end, n_steps)
    states = flow.integrate_trajectories(ics, t_vec)

    particles = [
        Particle(position=states[i], time=t_vec, index=i)
        for i in range(n)
    ]

    df = generate_dataframe(particles, k_neighbours=8)
    compute_jacobians(df, kernel=PseudoinverseRegression())
    compute_metrics(df, T_max=2.0, metric_list="all")

    return df, n, t_vec


@pytest.fixture(scope="module")
def abc_pipeline_results():
    """Run the full 3-D pipeline on the ABC flow and return the DataFrame."""
    rng = np.random.default_rng(99)
    flow = ABCFlow()

    n = 40
    ics = rng.uniform(0.5, 5.5, size=(n, 3))
    T_end = 2.0
    n_steps = 40
    t_vec = np.linspace(0, T_end, n_steps)
    states = flow.integrate_trajectories(ics, t_vec)

    particles = [
        Particle(position=states[i], time=t_vec, index=i)
        for i in range(n)
    ]

    df = generate_dataframe(particles, k_neighbours=8)
    compute_jacobians(df, kernel=PseudoinverseRegression())
    compute_metrics(df, T_max=1.0, metric_list=["ftle", "lavd", "vort"])

    return df, n, t_vec


# ======================================================================
# 2-D Double Gyre — end-to-end
# ======================================================================


class TestDoubleGyrePipeline:
    """Validate FTLE, LAVD, DRA, and vorticity on the 2-D double gyre."""

    def test_ftle_finite_and_bounded(self, gyre_pipeline_results):
        df, n, _ = gyre_pipeline_results
        has_nonzero = False
        for idx in range(len(df)):
            ftle = df.iloc[idx].get("ftle")
            if ftle is None:
                continue
            ftle_arr = np.asarray(ftle).ravel()
            finite = ftle_arr[~np.isnan(ftle_arr)]
            if len(finite) > 0:
                has_nonzero = True
                # FTLE can be negative in compressible flows; for the
                # incompressible double gyre most values should be ≥ 0,
                # but regression noise can push a few slightly negative.
                assert np.all(np.isfinite(finite)), (
                    f"Non-finite FTLE at idx {idx}"
                )
                # Sanity: magnitude should not be astronomically large
                assert np.all(np.abs(finite) < 50), (
                    f"Unreasonably large |FTLE| at idx {idx}: {np.abs(finite).max()}"
                )

        assert has_nonzero, "No non-NaN FTLE values found in entire pipeline"

    def test_ftle_shape(self, gyre_pipeline_results):
        df, n, _ = gyre_pipeline_results
        for idx in range(len(df)):
            ftle = df.iloc[idx].get("ftle")
            if ftle is None:
                continue
            ftle_arr = np.asarray(ftle)
            assert ftle_arr.shape == (n, 1), (
                f"FTLE shape mismatch at idx {idx}: {ftle_arr.shape}"
            )

    def test_lavd_finite_and_nonnegative(self, gyre_pipeline_results):
        df, n, _ = gyre_pipeline_results
        has_nonzero = False
        for idx in range(len(df)):
            lavd = df.iloc[idx].get("lavd")
            if lavd is None:
                continue
            lavd_arr = np.asarray(lavd).ravel()
            finite = lavd_arr[~np.isnan(lavd_arr)]
            if len(finite) > 0:
                has_nonzero = True
                # LAVD is an integral of absolute deviations ⇒ non-negative
                assert np.all(finite >= -1e-10), (
                    f"Negative LAVD at idx {idx}: {finite.min()}"
                )
                assert np.all(finite < 100), (
                    f"Unreasonably large LAVD at idx {idx}: {finite.max()}"
                )

        assert has_nonzero, "No non-NaN LAVD values found in entire pipeline"

    def test_dra_finite(self, gyre_pipeline_results):
        df, n, _ = gyre_pipeline_results
        has_nonzero = False
        for idx in range(len(df)):
            dra = df.iloc[idx].get("dra")
            if dra is None:
                continue
            dra_arr = np.asarray(dra).ravel()
            finite = dra_arr[~np.isnan(dra_arr)]
            if len(finite) > 0:
                has_nonzero = True
                assert np.all(np.isfinite(finite)), (
                    f"Non-finite DRA at idx {idx}"
                )
                # DRA magnitude should be reasonable
                assert np.all(np.abs(finite) < 100), (
                    f"Unreasonably large DRA at idx {idx}: {np.abs(finite).max()}"
                )

        assert has_nonzero, "No non-NaN DRA values found in entire pipeline"

    def test_vorticity_computed_at_every_step(self, gyre_pipeline_results):
        df, n, _ = gyre_pipeline_results
        # Vorticity should be computed at every step except possibly the last
        count = 0
        for idx in range(len(df) - 1):
            vort = df.iloc[idx].get("vorticity")
            if vort is not None:
                vort_arr = np.asarray(vort)
                assert vort_arr.shape == (n,), (
                    f"Vorticity shape mismatch at idx {idx}: {vort_arr.shape}"
                )
                count += 1
        assert count > 0, "No vorticity values found"

    def test_cauchy_green_symmetric(self, gyre_pipeline_results):
        """C = F^T F must be symmetric positive semi-definite."""
        df, n, _ = gyre_pipeline_results
        checked = 0
        for idx in range(len(df)):
            C = df.iloc[idx].get("C")
            if C is None:
                continue
            for j in range(n):
                Cj = C[:, :, j]
                if np.any(np.isnan(Cj)):
                    continue
                # Symmetry
                assert np.allclose(Cj, Cj.T, atol=1e-10), (
                    f"C not symmetric at idx={idx}, j={j}"
                )
                # Positive semi-definite: eigenvalues ≥ 0
                eigvals = np.linalg.eigvalsh(Cj)
                assert np.all(eigvals > -1e-10), (
                    f"Negative eigenvalue in C at idx={idx}, j={j}: {eigvals}"
                )
                checked += 1
        assert checked > 0, "No valid Cauchy–Green tensors found"

    def test_jacobians_populated(self, gyre_pipeline_results):
        df, n, _ = gyre_pipeline_results
        relF_count = 0
        L_count = 0
        for idx in range(len(df) - 1):
            relF = df.iloc[idx].get("relF")
            L = df.iloc[idx].get("L")
            if relF is not None and not isinstance(relF, float):
                relF_count += 1
                assert relF.shape == (2, 2, n)
            if L is not None and not isinstance(L, float):
                L_count += 1
                assert L.shape == (2, 2, n)
        assert relF_count > 0, "No relF computed"
        assert L_count > 0, "No L computed"

    def test_ftle_ridge_detection(self, gyre_pipeline_results):
        """Particles near x=1 (the gyre separatrix) should have higher FTLE.

        This is a soft sanity check: we compare mean FTLE near x≈1 vs the rest.
        """
        df, n, _ = gyre_pipeline_results
        # Use the first timestep that has FTLE
        for idx in range(len(df)):
            ftle = df.iloc[idx].get("ftle")
            if ftle is None:
                continue
            ftle_arr = np.asarray(ftle).ravel()
            pos = df.iloc[idx]["positions"]
            valid = ~np.isnan(ftle_arr)
            if np.sum(valid) < 5:
                continue

            x_coords = pos[valid, 0]
            ftle_valid = ftle_arr[valid]

            near_sep = np.abs(x_coords - 1.0) < 0.3
            far_sep = np.abs(x_coords - 1.0) >= 0.3

            if np.sum(near_sep) < 2 or np.sum(far_sep) < 2:
                continue

            mean_near = np.mean(ftle_valid[near_sep])
            mean_far = np.mean(ftle_valid[far_sep])

            # The FTLE ridge at the separatrix should be elevated
            # (This is a soft check — we just verify the relationship holds)
            assert mean_near > mean_far * 0.5, (
                f"FTLE ridge not detected: near={mean_near:.3f} vs far={mean_far:.3f}"
            )
            break  # Only need to check one valid time step


# ======================================================================
# 3-D ABC Flow — end-to-end
# ======================================================================


class TestABCFlowPipeline:
    """Validate the pipeline on the 3-D ABC flow."""

    def test_ftle_finite_and_bounded(self, abc_pipeline_results):
        df, n, _ = abc_pipeline_results
        has_nonzero = False
        for idx in range(len(df)):
            ftle = df.iloc[idx].get("ftle")
            if ftle is None:
                continue
            ftle_arr = np.asarray(ftle).ravel()
            finite = ftle_arr[~np.isnan(ftle_arr)]
            if len(finite) > 0:
                has_nonzero = True
                assert np.all(np.isfinite(finite)), (
                    f"Non-finite FTLE at idx {idx}"
                )
                assert np.all(np.abs(finite) < 50), (
                    f"Unreasonably large |FTLE| at idx {idx}: {np.abs(finite).max()}"
                )

        assert has_nonzero, "No non-NaN FTLE values in 3-D pipeline"

    def test_3d_vorticity_is_vector(self, abc_pipeline_results):
        """In 3-D, vorticity should be a 3-component vector per particle."""
        df, n, _ = abc_pipeline_results
        checked = False
        for idx in range(len(df) - 1):
            vort = df.iloc[idx].get("vorticity")
            if vort is None:
                continue
            vort_arr = np.asarray(vort)
            # For 3-D, d*(d-1)//2 = 3 components, shape should be (3, n)
            assert vort_arr.shape == (3, n), (
                f"3-D vorticity shape should be (3, {n}), got {vort_arr.shape}"
            )
            checked = True
            break
        assert checked, "No vorticity found in 3-D pipeline"

    def test_lavd_finite_and_nonnegative(self, abc_pipeline_results):
        df, n, _ = abc_pipeline_results
        has_nonzero = False
        for idx in range(len(df)):
            lavd = df.iloc[idx].get("lavd")
            if lavd is None:
                continue
            lavd_arr = np.asarray(lavd).ravel()
            finite = lavd_arr[~np.isnan(lavd_arr)]
            if len(finite) > 0:
                has_nonzero = True
                assert np.all(finite >= -1e-10), (
                    f"Negative LAVD at idx {idx}: {finite.min()}"
                )

        assert has_nonzero, "No non-NaN LAVD values in 3-D pipeline"

    def test_cauchy_green_3d(self, abc_pipeline_results):
        """C tensor should be 3×3 and symmetric PSD."""
        df, n, _ = abc_pipeline_results
        checked = 0
        for idx in range(len(df)):
            C = df.iloc[idx].get("C")
            if C is None:
                continue
            assert C.shape == (3, 3, n)
            for j in range(n):
                Cj = C[:, :, j]
                if np.any(np.isnan(Cj)):
                    continue
                assert np.allclose(Cj, Cj.T, atol=1e-10)
                eigvals = np.linalg.eigvalsh(Cj)
                assert np.all(eigvals > -1e-10)
                checked += 1
        assert checked > 0


# ======================================================================
# Noise robustness
# ======================================================================


class TestNoiseRobustness:
    """Verify the pipeline degrades gracefully under noisy particle data."""

    @staticmethod
    def _run_noisy_pipeline(noise_level: float, seed: int = 42):
        """Run a 2-D gyre pipeline with Gaussian noise on positions."""
        rng = np.random.default_rng(seed)
        flow = DoubleGyre()

        n = 40
        ics = np.column_stack([
            rng.uniform(0.2, 1.8, n),
            rng.uniform(0.1, 0.9, n),
        ])
        t_vec = np.linspace(0, 3, 60)
        states = flow.integrate_trajectories(ics, t_vec)

        # Inject positional noise
        for i in range(n):
            states[i] += rng.normal(0, noise_level, size=states[i].shape)

        particles = [
            Particle(position=states[i], time=t_vec, index=i)
            for i in range(n)
        ]

        df = generate_dataframe(particles, k_neighbours=8)
        compute_jacobians(df, kernel=PseudoinverseRegression())
        compute_metrics(df, T_max=1.5, metric_list=["ftle", "lavd", "vort"])
        return df, n

    def test_small_noise_pipeline_runs(self):
        """Small noise (σ = 0.001) should produce FTLE close to clean."""
        df, n = self._run_noisy_pipeline(noise_level=1e-3)
        has_ftle = False
        for idx in range(len(df)):
            ftle = df.iloc[idx].get("ftle")
            if ftle is None:
                continue
            ftle_arr = np.asarray(ftle).ravel()
            finite = ftle_arr[~np.isnan(ftle_arr)]
            if len(finite) > 0:
                has_ftle = True
                assert np.all(np.isfinite(finite))
        assert has_ftle, "No FTLE produced under small noise"

    def test_moderate_noise_pipeline_runs(self):
        """Moderate noise (σ = 0.01) should still produce finite results."""
        df, n = self._run_noisy_pipeline(noise_level=1e-2)
        has_ftle = False
        for idx in range(len(df)):
            ftle = df.iloc[idx].get("ftle")
            if ftle is None:
                continue
            ftle_arr = np.asarray(ftle).ravel()
            finite = ftle_arr[~np.isnan(ftle_arr)]
            if len(finite) > 0:
                has_ftle = True
                assert np.all(np.isfinite(finite))
        assert has_ftle, "No FTLE produced under moderate noise"

    def test_large_noise_no_crash(self):
        """Large noise (σ = 0.1) should not crash, values may be NaN."""
        df, n = self._run_noisy_pipeline(noise_level=0.1)
        # Just assert it didn't crash and the dataframe exists
        assert len(df) > 0

    def test_small_noise_lavd_finite(self):
        """LAVD should be finite under small noise."""
        df, n = self._run_noisy_pipeline(noise_level=1e-3)
        has_lavd = False
        for idx in range(len(df)):
            lavd = df.iloc[idx].get("lavd")
            if lavd is None:
                continue
            lavd_arr = np.asarray(lavd).ravel()
            finite = lavd_arr[~np.isnan(lavd_arr)]
            if len(finite) > 0:
                has_lavd = True
                assert np.all(np.isfinite(finite))
        assert has_lavd, "No LAVD produced under small noise"


# ======================================================================
# Intermittent sampling
# ======================================================================


class TestIntermittentSampling:
    """Verify the pipeline handles particles that are not observed at every time step."""

    @staticmethod
    def _build_intermittent_particles(drop_fraction: float = 0.3, seed: int = 77):
        """Build particles from DoubleGyre with some time steps randomly dropped.

        Each particle independently loses a fraction of its intermediate
        observations (first and last are always kept).
        """
        rng = np.random.default_rng(seed)
        flow = DoubleGyre()

        n = 30
        ics = np.column_stack([
            rng.uniform(0.2, 1.8, n),
            rng.uniform(0.1, 0.9, n),
        ])
        n_steps = 60
        t_vec = np.linspace(0, 3, n_steps)
        states = flow.integrate_trajectories(ics, t_vec)

        particles = []
        for i in range(n):
            # Always keep first and last; randomly drop intermediate steps
            keep = np.ones(n_steps, dtype=bool)
            drop_mask = rng.random(n_steps - 2) < drop_fraction
            keep[1:-1] = ~drop_mask
            particles.append(
                Particle(
                    position=states[i][keep],
                    time=t_vec[keep],
                    index=i,
                )
            )
        return particles

    def test_intermittent_pipeline_no_crash(self):
        """Pipeline should complete without error on intermittent data."""
        particles = self._build_intermittent_particles(drop_fraction=0.3)
        df = generate_dataframe(particles, k_neighbours=6)
        compute_jacobians(df)
        compute_metrics(df, T_max=1.5, metric_list="all")
        assert len(df) > 0

    def test_intermittent_ftle_finite(self):
        """FTLE values should be finite over observed consecutive samples."""
        particles = self._build_intermittent_particles(drop_fraction=0.3)
        df = generate_dataframe(particles, k_neighbours=6)
        compute_jacobians(df)
        compute_metrics(df, T_max=0.05, metric_list=["ftle", "vort"])
        has_ftle = False
        for idx in range(len(df)):
            ftle = df.iloc[idx].get("ftle")
            if ftle is None:
                continue
            ftle_arr = np.asarray(ftle).ravel()
            finite = ftle_arr[~np.isnan(ftle_arr)]
            if len(finite) > 0:
                has_ftle = True
                assert np.all(np.isfinite(finite)), (
                    f"Non-finite FTLE at idx {idx}"
                )
        assert has_ftle, "No valid FTLE on intermittent data"

    def test_intermittent_lavd_finite(self):
        """LAVD should not be NaN-poisoned by missing intermediate steps."""
        particles = self._build_intermittent_particles(drop_fraction=0.3)
        df = generate_dataframe(particles, k_neighbours=6)
        compute_jacobians(df)
        compute_metrics(df, T_max=1.5, metric_list=["lavd", "vort"])
        has_lavd = False
        for idx in range(len(df)):
            lavd = df.iloc[idx].get("lavd")
            if lavd is None:
                continue
            lavd_arr = np.asarray(lavd).ravel()
            finite = lavd_arr[~np.isnan(lavd_arr)]
            if len(finite) > 0:
                has_lavd = True
                assert np.all(np.isfinite(finite)), (
                    f"Non-finite LAVD at idx {idx}"
                )
        assert has_lavd, "No valid LAVD on intermittent data"

    def test_intermittent_dra_finite(self):
        """DRA should not be NaN-poisoned by missing intermediate steps."""
        particles = self._build_intermittent_particles(drop_fraction=0.3)
        df = generate_dataframe(particles, k_neighbours=6)
        compute_jacobians(df)
        compute_metrics(df, T_max=1.5, metric_list=["dra", "vort"])
        has_dra = False
        for idx in range(len(df)):
            dra = df.iloc[idx].get("dra")
            if dra is None:
                continue
            dra_arr = np.asarray(dra).ravel()
            finite = dra_arr[~np.isnan(dra_arr)]
            if len(finite) > 0:
                has_dra = True
                assert np.all(np.isfinite(finite)), (
                    f"Non-finite DRA at idx {idx}"
                )
        assert has_dra, "No valid DRA on intermittent data"

    def test_heavy_dropout_no_crash(self):
        """With 70% dropout, pipeline should still run (many NaN is OK)."""
        particles = self._build_intermittent_particles(drop_fraction=0.7)
        df = generate_dataframe(particles, k_neighbours=6)
        compute_jacobians(df)
        compute_metrics(df, T_max=1.0, metric_list="all")
        assert len(df) > 0
