"""Tests for regression kernels."""

import numpy as np
import pytest

from lgr.regression import (
    GaussianKernelRegression,
    PseudoinverseRegression,
)


class TestPseudoinverseRegression:
    def test_exact_recovery(self):
        """With noise-free data, F should be recovered exactly."""
        rng = np.random.default_rng(42)
        F_true = np.array([[1.1, 0.2], [0.0, 0.9]])
        X0 = rng.standard_normal((2, 20))
        X1 = F_true @ X0

        kernel = PseudoinverseRegression()
        F_est = kernel(X0, X1)
        np.testing.assert_allclose(F_est, F_true, atol=1e-10)

    def test_with_regularization(self):
        """Regularized version should still produce reasonable results."""
        rng = np.random.default_rng(42)
        F_true = np.array([[1.0, 0.0], [0.0, 1.0]])
        X0 = rng.standard_normal((2, 50))
        X1 = F_true @ X0 + rng.standard_normal((2, 50)) * 0.01

        kernel = PseudoinverseRegression(regularization=1e-4)
        F_est = kernel(X0, X1)
        np.testing.assert_allclose(F_est, F_true, atol=0.1)

    def test_output_shape(self):
        kernel = PseudoinverseRegression()
        F = kernel(np.random.randn(3, 10), np.random.randn(3, 10))
        assert F.shape == (3, 3)

    def test_name(self):
        assert PseudoinverseRegression().name == "pseudoinverse"

    def test_repr(self):
        assert "PseudoinverseRegression" in repr(PseudoinverseRegression())


class TestGaussianKernelRegression:
    def test_exact_recovery(self):
        rng = np.random.default_rng(42)
        F_true = np.array([[1.1, 0.2], [-0.1, 0.9]])
        X0 = rng.standard_normal((2, 30))
        X1 = F_true @ X0

        kernel = GaussianKernelRegression(sigma=1.0, regularization=0.0)
        F_est = kernel(X0, X1)
        np.testing.assert_allclose(F_est, F_true, atol=1e-6)

    def test_auto_sigma(self):
        """When sigma is None, it should be estimated from data."""
        rng = np.random.default_rng(42)
        X0 = rng.standard_normal((2, 20))
        X1 = rng.standard_normal((2, 20))
        kernel = GaussianKernelRegression(sigma=None)
        F = kernel(X0, X1)
        assert F.shape == (2, 2)
        assert not np.any(np.isnan(F))

    def test_name(self):
        assert GaussianKernelRegression().name == "gaussian"
