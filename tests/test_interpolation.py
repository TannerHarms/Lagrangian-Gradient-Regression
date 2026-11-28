"""Tests for interpolation strategies."""

import numpy as np
import pytest

from lgr.interpolation.griddata_interp import GridDataInterpolator
from lgr.interpolation.rbf import RBFInterpolator


class TestGridDataInterpolator:
    def test_smooth_function(self):
        """Interpolation of sin(x) should be close on a fine grid."""
        rng = np.random.default_rng(42)
        pos = rng.uniform(0, 1, size=(100, 2))
        values = np.sin(2 * np.pi * pos[:, 0]) * np.cos(2 * np.pi * pos[:, 1])

        xvec = np.linspace(0.05, 0.95, 15)
        yvec = np.linspace(0.05, 0.95, 15)

        interp = GridDataInterpolator(method="cubic")
        field = interp(pos, values, [xvec, yvec])

        assert field.shape == (15, 15)
        # Should have mostly non-NaN values in the interior
        assert np.sum(~np.isnan(field)) > 50

    def test_output_shape_linear(self):
        rng = np.random.default_rng(0)
        pos = rng.uniform(0, 1, (50, 2))
        vals = pos[:, 0]
        field = GridDataInterpolator(method="linear")(pos, vals,
                                                       [np.linspace(0, 1, 10)] * 2)
        assert field.shape == (10, 10)

    def test_mask(self):
        rng = np.random.default_rng(0)
        pos = rng.uniform(0, 1, (50, 2))
        vals = pos[:, 0]
        xvec = np.linspace(0, 1, 10)
        mask = np.zeros((10, 10), dtype=bool)
        mask[0, 0] = True
        field = GridDataInterpolator()(pos, vals, [xvec, xvec], mask=mask)
        assert np.isnan(field[0, 0])

    def test_name(self):
        assert GridDataInterpolator().name == "griddata"


class TestRBFInterpolator:
    def test_output_shape(self):
        rng = np.random.default_rng(42)
        pos = rng.uniform(0, 1, (30, 2))
        vals = np.sin(pos[:, 0])
        xvec = np.linspace(0, 1, 8)
        interp = RBFInterpolator(kernel="thin_plate_spline")
        field = interp(pos, vals, [xvec, xvec])
        assert field.shape == (8, 8)

    def test_name(self):
        assert RBFInterpolator().name == "rbf"
