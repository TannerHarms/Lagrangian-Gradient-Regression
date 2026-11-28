"""Tests for new algorithmic extensions.

Covers:
- Epanechnikov, LOWESS, and GPR regression kernels
- Generic data ingestion (from_csv, from_parquet)
- Uncertainty propagation (regression residuals → σ_FTLE)
- Compressibility diagnostic (divergence accumulation, det(F))
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lgr.core.dataframe import generate_dataframe
from lgr.core.particle import Particle
from lgr.core.pipeline import compute_jacobians, compute_metrics
from lgr.data.ingestion import _particles_from_dataframe, from_csv
from lgr.flows.gyre import DoubleGyre
from lgr.flows.abc_flow import ABCFlow
from lgr.metrics.divergence import DivergenceMetric, COL_DIVERGENCE, COL_DET_F
from lgr.metrics.uncertainty import (
    COL_FTLE_UNCERTAINTY,
    COL_RESIDUAL_VAR,
    COL_F_COV_TRACE,
    residual_covariance,
    ftle_uncertainty,
    UncertaintyMetric,
)
from lgr.regression.epanechnikov import EpanechnikovRegression
from lgr.regression.gpr import GPRegression
from lgr.regression.lowess import LOWESSRegression


# =====================================================================
# Fixtures
# =====================================================================


@pytest.fixture
def known_F_data():
    """Known deformation gradient with synthetic neighbour data."""
    rng = np.random.default_rng(99)
    F_true = np.array([[1.1, 0.2], [0.0, 0.9]])
    X0 = rng.standard_normal((2, 20))
    X1 = F_true @ X0
    return F_true, X0, X1


@pytest.fixture
def noisy_F_data():
    """Known F with small Gaussian noise on X1."""
    rng = np.random.default_rng(99)
    F_true = np.array([[1.1, 0.2], [0.0, 0.9]])
    X0 = rng.standard_normal((2, 20))
    X1 = F_true @ X0 + 0.01 * rng.standard_normal((2, 20))
    return F_true, X0, X1


@pytest.fixture(scope="module")
def gyre_pipeline():
    """Double-gyre pipeline results (module-scoped for reuse)."""
    rng = np.random.default_rng(0)
    n = 40
    ics = np.column_stack([
        rng.uniform(0.1, 1.9, n),
        rng.uniform(0.1, 0.9, n),
    ])
    t_vec = np.linspace(0, 4, 60)
    flow = DoubleGyre()
    states = flow.integrate_trajectories(ics, t_vec)
    particles = [Particle(position=states[i], time=t_vec, index=i) for i in range(n)]
    return particles, t_vec


# =====================================================================
# Regression Kernels — Epanechnikov
# =====================================================================


class TestEpanechnikovRegression:
    def test_exact_recovery(self, known_F_data):
        F_true, X0, X1 = known_F_data
        kernel = EpanechnikovRegression()
        F_est = kernel(X0, X1)
        np.testing.assert_allclose(F_est, F_true, atol=1e-8)

    def test_with_bandwidth(self, known_F_data):
        _, X0, X1 = known_F_data
        kernel = EpanechnikovRegression(bandwidth=2.0)
        F = kernel(X0, X1)
        assert F.shape == (2, 2)
        assert not np.any(np.isnan(F))

    def test_with_regularization(self, noisy_F_data):
        F_true, X0, X1 = noisy_F_data
        kernel = EpanechnikovRegression(regularization=1e-4)
        F_est = kernel(X0, X1)
        np.testing.assert_allclose(F_est, F_true, atol=0.1)

    def test_3d(self):
        rng = np.random.default_rng(7)
        X0 = rng.standard_normal((3, 15))
        X1 = rng.standard_normal((3, 15))
        F = EpanechnikovRegression()(X0, X1)
        assert F.shape == (3, 3)

    def test_name(self):
        assert EpanechnikovRegression().name == "epanechnikov"

    def test_repr(self):
        assert "EpanechnikovRegression" in repr(EpanechnikovRegression())


# =====================================================================
# Regression Kernels — LOWESS
# =====================================================================


class TestLOWESSRegression:
    def test_exact_recovery(self, known_F_data):
        F_true, X0, X1 = known_F_data
        kernel = LOWESSRegression()
        F_est = kernel(X0, X1)
        np.testing.assert_allclose(F_est, F_true, atol=1e-8)

    def test_with_regularization(self, noisy_F_data):
        F_true, X0, X1 = noisy_F_data
        kernel = LOWESSRegression(regularization=1e-4)
        F_est = kernel(X0, X1)
        np.testing.assert_allclose(F_est, F_true, atol=0.1)

    def test_3d(self):
        rng = np.random.default_rng(7)
        X0 = rng.standard_normal((3, 15))
        X1 = rng.standard_normal((3, 15))
        F = LOWESSRegression()(X0, X1)
        assert F.shape == (3, 3)

    def test_name(self):
        assert LOWESSRegression().name == "lowess"

    def test_repr(self):
        assert "LOWESSRegression" in repr(LOWESSRegression())


# =====================================================================
# Regression Kernels — GPR
# =====================================================================


class TestGPRegression:
    def test_exact_recovery(self, known_F_data):
        F_true, X0, X1 = known_F_data
        kernel = GPRegression(length_scale=1.0, noise_variance=1e-8)
        F_est = kernel(X0, X1)
        np.testing.assert_allclose(F_est, F_true, atol=1e-4)

    def test_posterior_covariance_shape(self, known_F_data):
        _, X0, X1 = known_F_data
        gpr = GPRegression()
        gpr(X0, X1)
        assert gpr.posterior_covariance is not None
        d = X0.shape[0]
        assert gpr.posterior_covariance.shape == (d * d, d * d)

    def test_posterior_covariance_positive_semidefinite(self, known_F_data):
        _, X0, X1 = known_F_data
        gpr = GPRegression(noise_variance=0.01)
        gpr(X0, X1)
        eigvals = np.linalg.eigvalsh(gpr.posterior_covariance)
        assert np.all(eigvals >= -1e-10)

    def test_3d(self):
        rng = np.random.default_rng(7)
        X0 = rng.standard_normal((3, 15))
        X1 = rng.standard_normal((3, 15))
        gpr = GPRegression()
        F = gpr(X0, X1)
        assert F.shape == (3, 3)
        assert gpr.posterior_covariance.shape == (9, 9)

    def test_auto_length_scale(self, known_F_data):
        _, X0, X1 = known_F_data
        gpr = GPRegression(length_scale=None)
        F = gpr(X0, X1)
        assert F.shape == (2, 2)
        assert not np.any(np.isnan(F))

    def test_name(self):
        assert GPRegression().name == "gpr"

    def test_repr(self):
        assert "GPRegression" in repr(GPRegression())


# =====================================================================
# Kernels in full pipeline
# =====================================================================


class TestKernelsInPipeline:
    """Verify that each new kernel works end-to-end in the LGR pipeline."""

    @pytest.mark.parametrize("kernel", [
        EpanechnikovRegression(),
        LOWESSRegression(),
        GPRegression(noise_variance=1e-6),
    ], ids=["epanechnikov", "lowess", "gpr"])
    def test_pipeline_produces_ftle(self, kernel, gyre_pipeline):
        particles, _ = gyre_pipeline
        df = generate_dataframe(particles, k_neighbours=6)
        compute_jacobians(df, kernel=kernel)
        compute_metrics(df, T_max=2.0, metric_list=["ftle"])
        # At least one row should have finite FTLE values
        has_ftle = False
        for idx in range(len(df)):
            ftle = df.iloc[idx].get("ftle")
            if ftle is not None and np.any(np.isfinite(ftle)):
                has_ftle = True
                break
        assert has_ftle, f"No finite FTLE values with kernel {kernel.name}"


# =====================================================================
# Generic Data Ingestion
# =====================================================================


class TestDataIngestion:
    def test_from_csv_2d(self, tmp_path):
        """Load 2-D trajectory data from CSV."""
        csv_path = tmp_path / "traj.csv"
        # 3 particles, 5 time steps each
        rows = []
        for pid in range(3):
            for ti in range(5):
                rows.append({
                    "id": pid,
                    "t": ti * 0.1,
                    "x": pid * 1.0 + ti * 0.01,
                    "y": pid * 0.5 + ti * 0.02,
                })
        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False)

        particles = from_csv(csv_path)
        assert len(particles) == 3
        assert particles[0].dim == 2
        assert particles[0].n_times == 5

    def test_from_csv_3d_with_velocity(self, tmp_path):
        """Load 3-D trajectory data with velocity from CSV."""
        csv_path = tmp_path / "traj3d.csv"
        rows = []
        for pid in range(2):
            for ti in range(4):
                rows.append({
                    "id": pid,
                    "t": ti * 0.1,
                    "x": pid + ti * 0.1,
                    "y": ti * 0.2,
                    "z": ti * 0.05,
                    "u": 0.1,
                    "v": 0.2,
                    "w": 0.05,
                })
        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False)

        particles = from_csv(csv_path)
        assert len(particles) == 2
        assert particles[0].dim == 3
        assert particles[0].velocity is not None
        assert particles[0].velocity.shape == (4, 3)

    def test_custom_column_map(self, tmp_path):
        """Custom column names via column_map."""
        csv_path = tmp_path / "custom.csv"
        rows = []
        for pid in range(2):
            for ti in range(3):
                rows.append({
                    "drifter_id": pid,
                    "timestamp": ti * 10.0,
                    "lon": pid * 100.0,
                    "lat": pid * 50.0,
                })
        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False)

        particles = from_csv(
            csv_path,
            column_map={
                "id": "drifter_id",
                "time": "timestamp",
                "x": "lon",
                "y": "lat",
            },
        )
        assert len(particles) == 2
        assert particles[0].dim == 2

    def test_missing_required_column(self, tmp_path):
        """Raise ValueError when a required column is missing."""
        csv_path = tmp_path / "bad.csv"
        pd.DataFrame({"a": [1], "b": [2]}).to_csv(csv_path, index=False)
        with pytest.raises(ValueError, match="Required column"):
            from_csv(csv_path)

    def test_single_snapshot_skipped(self, tmp_path):
        """Particles with only 1 observation are dropped."""
        csv_path = tmp_path / "sparse.csv"
        rows = [
            {"id": 0, "t": 0.0, "x": 1.0, "y": 2.0},  # only 1 row
            {"id": 1, "t": 0.0, "x": 3.0, "y": 4.0},
            {"id": 1, "t": 0.1, "x": 3.1, "y": 4.1},
        ]
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        particles = from_csv(csv_path)
        assert len(particles) == 1  # particle 0 skipped

    def test_from_dataframe_direct(self):
        """Test the internal _particles_from_dataframe helper."""
        df = pd.DataFrame({
            "id": [0, 0, 0, 1, 1, 1],
            "t": [0, 1, 2, 0, 1, 2],
            "x": [0, 0.1, 0.2, 1, 1.1, 1.2],
            "y": [0, 0.05, 0.1, 0, 0.05, 0.1],
        })
        particles = _particles_from_dataframe(df)
        assert len(particles) == 2
        np.testing.assert_allclose(particles[0].time, [0, 1, 2])


# =====================================================================
# Uncertainty Propagation
# =====================================================================


class TestResidualCovariance:
    def test_zero_noise_gives_zero_variance(self, known_F_data):
        F_true, X0, X1 = known_F_data
        sigma2, cov = residual_covariance(X0, X1, F_true)
        assert sigma2 < 1e-20
        assert cov.shape == (4, 4)
        np.testing.assert_allclose(cov, 0.0, atol=1e-18)

    def test_noisy_gives_positive_variance(self, noisy_F_data):
        F_true, X0, X1 = noisy_F_data
        # Use approximate F from pseudoinverse
        F_est = X1 @ np.linalg.pinv(X0)
        sigma2, cov = residual_covariance(X0, X1, F_est)
        assert sigma2 > 0
        assert np.all(np.diag(cov) >= 0)


class TestFTLEUncertainty:
    def test_zero_covariance_gives_zero_uncertainty(self):
        F = np.array([[2.0, 0.0], [0.0, 0.5]])
        cov = np.zeros((4, 4))
        sigma = ftle_uncertainty(F, cov, T=1.0)
        assert sigma == 0.0

    def test_positive_covariance_gives_positive_uncertainty(self):
        F = np.array([[2.0, 0.1], [0.0, 0.5]])
        cov = 0.001 * np.eye(4)
        sigma = ftle_uncertainty(F, cov, T=1.0)
        assert sigma > 0

    def test_scales_with_noise(self):
        """Larger noise → larger FTLE uncertainty."""
        F = np.array([[1.5, 0.2], [0.0, 0.8]])
        sigma_small = ftle_uncertainty(F, 0.001 * np.eye(4), T=1.0)
        sigma_large = ftle_uncertainty(F, 0.01 * np.eye(4), T=1.0)
        assert sigma_large > sigma_small


class TestUncertaintyInPipeline:
    def test_store_residuals_flag(self, gyre_pipeline):
        """compute_jacobians with store_residuals=True populates columns."""
        particles, _ = gyre_pipeline
        df = generate_dataframe(particles, k_neighbours=6)
        compute_jacobians(df, store_residuals=True)

        # Check that residual columns exist and have arrays
        rv = df.iloc[0].get(COL_RESIDUAL_VAR)
        ct = df.iloc[0].get(COL_F_COV_TRACE)
        assert rv is not None
        assert ct is not None
        assert isinstance(rv, np.ndarray)
        assert isinstance(ct, np.ndarray)
        assert np.any(np.isfinite(rv))
        assert np.any(np.isfinite(ct))
        # Residual variance should be small for well-resolved flow
        finite_rv = rv[np.isfinite(rv)]
        assert np.median(finite_rv) < 1.0


# =====================================================================
# Compressibility Diagnostic
# =====================================================================


class TestDivergenceMetric:
    def test_incompressible_flow_divergence_near_zero(self, gyre_pipeline):
        """Double gyre is incompressible — accumulated divergence ≈ 0."""
        particles, _ = gyre_pipeline
        df = generate_dataframe(particles, k_neighbours=6)
        compute_jacobians(df)

        metric = DivergenceMetric()
        n_particles = df.iloc[0]["positions"].shape[0]
        d = 2

        # Find a valid time window
        n_steps = len(df)
        idx0 = 0
        idx1 = min(30, n_steps - 1)

        div = metric.compute(df, idx0, idx1, n_particles=n_particles, d=d)
        assert div.shape == (n_particles,)
        # For incompressible flow, divergence should be near zero
        # (with some estimation error)
        assert np.median(np.abs(div)) < 1.0

    def test_det_F_near_one_for_incompressible(self, gyre_pipeline):
        """For incompressible flow, det(F) ≈ 1."""
        particles, _ = gyre_pipeline
        df = generate_dataframe(particles, k_neighbours=6)
        compute_jacobians(df)

        n_particles = df.iloc[0]["positions"].shape[0]
        d = 2
        n_steps = len(df)
        idx0 = 0
        idx1 = min(30, n_steps - 1)

        det_f = DivergenceMetric.compute_det_F(df, idx0, idx1, n_particles, d)
        assert det_f.shape == (n_particles,)
        # Should be close to 1 (with some estimation error from regression)
        finite = det_f[np.isfinite(det_f)]
        assert len(finite) > 0
        np.testing.assert_allclose(finite, 1.0, atol=0.8)

    def test_3d_divergence(self):
        """Test divergence on 3-D ABC flow."""
        rng = np.random.default_rng(42)
        n = 20
        ics = rng.uniform(0, 2 * np.pi, size=(n, 3))
        t_vec = np.linspace(0, 1, 20)
        flow = ABCFlow()
        states = flow.integrate_trajectories(ics, t_vec)
        particles = [
            Particle(position=states[i], time=t_vec, index=i) for i in range(n)
        ]
        df = generate_dataframe(particles, k_neighbours=6)
        compute_jacobians(df)

        metric = DivergenceMetric()
        n_particles = df.iloc[0]["positions"].shape[0]
        div = metric.compute(df, 0, 10, n_particles=n_particles, d=3)
        assert div.shape == (n_particles,)
        # ABC flow is also incompressible
        assert np.median(np.abs(div)) < 1.0

    def test_name_and_registration(self):
        assert DivergenceMetric().name == "divergence"
        from lgr.metrics.base import get_metric
        cls = get_metric("divergence")
        assert cls is DivergenceMetric


# =====================================================================
# GPR uncertainty end-to-end
# =====================================================================


class TestGPRUncertaintyEndToEnd:
    def test_gpr_posterior_covariance_with_noise(self):
        """GPR posterior covariance grows with observation noise."""
        rng = np.random.default_rng(42)
        F_true = np.array([[1.1, 0.2], [0.0, 0.9]])
        X0 = rng.standard_normal((2, 15))
        X1 = F_true @ X0

        gpr_low = GPRegression(noise_variance=1e-6)
        gpr_low(X0, X1)
        trace_low = np.trace(gpr_low.posterior_covariance)

        gpr_high = GPRegression(noise_variance=0.1)
        gpr_high(X0, X1)
        trace_high = np.trace(gpr_high.posterior_covariance)

        assert trace_high > trace_low


# =====================================================================
# max_cond Jacobian filtering
# =====================================================================

from lgr.core.dataframe import COL_RELF


class TestMaxCondFiltering:
    """Tests for the max_cond parameter in compute_jacobians."""

    @pytest.fixture(scope="class")
    def gyre_particles(self):
        """Small double-gyre dataset for condition-number tests."""
        rng = np.random.default_rng(7)
        n = 60
        ics = np.column_stack([
            rng.uniform(0.1, 1.9, n),
            rng.uniform(0.1, 0.9, n),
        ])
        t_vec = np.linspace(0, 2, 30)
        flow = DoubleGyre()
        states = flow.integrate_trajectories(ics, t_vec)
        return [
            Particle(position=states[i], time=t_vec, index=i)
            for i in range(n)
        ]

    def test_max_cond_none_matches_default(self, gyre_particles):
        """max_cond=None should produce identical results to omitting it."""
        df1 = generate_dataframe(gyre_particles, k_neighbours=8)
        compute_jacobians(df1, max_cond=None)

        df2 = generate_dataframe(gyre_particles, k_neighbours=8)
        compute_jacobians(df2)

        for t in range(len(df1) - 1):
            F1 = df1.iloc[t][COL_RELF]
            F2 = df2.iloc[t][COL_RELF]
            np.testing.assert_array_equal(F1, F2)

    def test_strict_max_cond_discards_more(self, gyre_particles):
        """A strict (low) max_cond should produce weakly more NaN Jacobians."""
        df_lax = generate_dataframe(gyre_particles, k_neighbours=8)
        compute_jacobians(df_lax, max_cond=1e6)

        df_strict = generate_dataframe(gyre_particles, k_neighbours=8)
        compute_jacobians(df_strict, max_cond=2.0)

        nan_lax = sum(
            int(np.sum(np.isnan(df_lax.iloc[t][COL_RELF][0, 0, :])))
            for t in range(len(df_lax) - 1)
        )
        nan_strict = sum(
            int(np.sum(np.isnan(df_strict.iloc[t][COL_RELF][0, 0, :])))
            for t in range(len(df_strict) - 1)
        )
        assert nan_strict >= nan_lax

    def test_max_cond_does_not_affect_clean_data(self, gyre_particles):
        """With a generous threshold the results should be unchanged."""
        df1 = generate_dataframe(gyre_particles, k_neighbours=8)
        compute_jacobians(df1, max_cond=None)

        df2 = generate_dataframe(gyre_particles, k_neighbours=8)
        compute_jacobians(df2, max_cond=1e8)

        for t in range(len(df1) - 1):
            F1 = df1.iloc[t][COL_RELF]
            F2 = df2.iloc[t][COL_RELF]
            np.testing.assert_array_equal(F1, F2)
