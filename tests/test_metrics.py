"""Tests for LCS metric classes."""

import numpy as np
import pytest

from lgr.metrics.ftle import FTLEMetric
from lgr.metrics.lavd import LAVDMetric
from lgr.metrics.dra import DRAMetric
from lgr.metrics.vorticity import VorticityMetric
from lgr.metrics.cauchy_green import CauchyGreenTensor
from lgr.metrics.base import register_metric, get_metric, registered_metrics
from lgr.metrics.uncertainty import ftle_uncertainty, residual_covariance


class TestMetricRegistry:
    def test_ftle_registered(self):
        assert "ftle" in registered_metrics()

    def test_lavd_registered(self):
        assert "lavd" in registered_metrics()

    def test_dra_registered(self):
        assert "dra" in registered_metrics()

    def test_vort_registered(self):
        assert "vort" in registered_metrics()

    def test_get_metric(self):
        cls = get_metric("ftle")
        assert cls is FTLEMetric

    def test_unknown_metric_raises(self):
        with pytest.raises(KeyError):
            get_metric("nonexistent")


class TestDRAMetric:
    def test_requires_2d(self):
        assert DRAMetric.requires_2d is True

    def test_name(self):
        assert DRAMetric.name == "dra"


class TestFTLEMetric:
    def test_requires_2d_false(self):
        assert FTLEMetric.requires_2d is False

    def test_name(self):
        assert FTLEMetric.name == "ftle"


class TestVorticityMetric:
    def test_name(self):
        assert VorticityMetric.name == "vort"


class TestUncertaintyVecConvention:
    """`Cov(vec(F))` and the FTLE gradient must use the same ravel order."""

    @staticmethod
    def _fixture():
        rng = np.random.default_rng(0)
        # Anisotropic neighbourhood so that (X0 X0^T)^{-1} is far from isotropic;
        # with an isotropic Gramian the two Kronecker orderings coincide and the
        # bug is invisible.
        X0 = rng.normal(size=(2, 30)) * np.array([[1.0], [0.15]])
        F = np.array([[1.4, 0.3], [-0.2, 0.7]])
        X1 = F @ X0 + 0.01 * rng.normal(size=(2, 30))
        return X0, X1, F

    def test_residual_covariance_is_block_diagonal_in_the_row_index(self):
        X0, X1, F = self._fixture()
        sigma2, cov = residual_covariance(X0, X1, F)
        G_inv = np.linalg.inv(X0 @ X0.T)

        # Row-major vec: entry i*d + j is F[i, j], so each row of F occupies one
        # diagonal block with covariance sigma^2 * G_inv and rows are uncorrelated.
        d = 2
        for i in range(d):
            block = cov[i * d:(i + 1) * d, i * d:(i + 1) * d]
            np.testing.assert_allclose(block, sigma2 * G_inv, rtol=1e-12)
        np.testing.assert_allclose(cov[0:d, d:2 * d], 0.0, atol=1e-15)

    def test_ftle_uncertainty_matches_convention_free_delta_method(self):
        X0, X1, F = self._fixture()
        sigma2, cov = residual_covariance(X0, X1, F)
        T = 2.0

        # Independent derivation that never forms vec(F): the rows of F are
        # independent regressions with Cov(row_i) = sigma^2 (X0 X0^T)^{-1}, so
        # Var(lambda_max) = sum_i g[i] Cov g[i]^T with g = d lambda_max / dF.
        G_inv = np.linalg.inv(X0 @ X0.T)
        eigvals, eigvecs = np.linalg.eigh(F.T @ F)
        lam_max, v = eigvals[-1], eigvecs[:, -1]
        g = 2.0 * np.outer(F @ v, v)
        var_lam = sum(float(g[i] @ (sigma2 * G_inv) @ g[i]) for i in range(2))
        expected = np.sqrt(var_lam) / (2.0 * T * lam_max)

        assert ftle_uncertainty(F, cov, T) == pytest.approx(expected, rel=1e-10)
