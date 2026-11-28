"""Tests for flow models."""

import numpy as np
import pytest

from lgr.flows.gyre import DoubleGyre, DOUBLE_GYRE_DEFAULTS
from lgr.flows.bickley_jet import BickleyJet, BICKLEY_JET_DEFAULTS
from lgr.flows.abc_flow import ABCFlow, ABC_FLOW_DEFAULTS
from lgr.flows.registry import get_flow, registered_flows


class TestDoubleGyre:
    def test_velocity_shape(self, double_gyre):
        v = double_gyre.velocity(np.array([0.5, 0.5]), t=0.0)
        assert v.shape == (2,)

    def test_velocity_not_zero_at_interior(self, double_gyre):
        v = double_gyre.velocity(np.array([0.5, 0.5]), t=0.0)
        assert np.linalg.norm(v) > 0

    def test_gradient_shape(self, double_gyre):
        grad = double_gyre.gradient(np.array([0.5, 0.5]), t=0.0)
        assert grad.shape == (2, 2)

    def test_dim(self, double_gyre):
        assert double_gyre.dim == 2

    def test_name(self, double_gyre):
        assert double_gyre.name == "double_gyre"

    def test_default_parameters(self, double_gyre):
        for key in ("A", "epsilon", "omega"):
            assert key in double_gyre.parameters

    def test_integrate_trajectories(self, double_gyre):
        ics = np.array([[0.5, 0.5], [1.0, 0.5]])
        t_vec = np.linspace(0, 1, 20)
        states = double_gyre.integrate_trajectories(ics, t_vec)
        assert states.shape == (2, 20, 2)

    def test_no_gradient_raises(self):
        flow = DoubleGyre(include_gradient=False)
        with pytest.raises(NotImplementedError):
            flow.gradient(np.array([0.5, 0.5]), t=0.0)

    def test_has_gradient(self, double_gyre):
        assert double_gyre.has_gradient


class TestBickleyJet:
    @pytest.fixture()
    def jet(self):
        return BickleyJet()

    @pytest.fixture()
    def jet_nondim(self):
        return BickleyJet(nondimensional=True)

    def test_velocity_shape(self, jet):
        v = jet.velocity(np.array([0.0, 0.0]), t=0.0)
        assert v.shape == (2,)

    def test_jet_core_velocity(self, jet):
        """At y=0 the zonal jet is maximal; u should be large."""
        v = jet.velocity(np.array([0.0, 0.0]), t=0.0)
        assert np.abs(v[0]) > 1.0  # dimensional: O(60 m/s)

    def test_gradient_shape(self, jet):
        grad = jet.gradient(np.array([0.0, 0.0]), t=0.0)
        assert grad.shape == (2, 2)

    def test_dim(self, jet):
        assert jet.dim == 2

    def test_name(self, jet):
        assert jet.name == "bickley_jet"

    def test_default_parameters(self, jet):
        for key in ("U0", "L", "r0"):
            assert key in jet.parameters

    def test_nondimensional_mode(self, jet_nondim):
        v = jet_nondim.velocity(np.array([0.0, 0.0]), t=0.0)
        assert v.shape == (2,)
        # In nondimensional units the jet core velocity is O(1)
        assert np.abs(v[0]) > 0.5

    def test_no_gradient_raises(self):
        flow = BickleyJet(include_gradient=False)
        with pytest.raises(NotImplementedError):
            flow.gradient(np.array([0.0, 0.0]), t=0.0)

    def test_has_gradient(self, jet):
        assert jet.has_gradient

    def test_domain_has_extents(self, jet):
        dom = jet.domain
        assert "extents" in dom
        assert "Lx" in dom["extents"]
        assert dom["periodic"] == [True, False]
        assert dom["domain"][0] == [0.0, dom["extents"]["Lx"]]

    def test_periodic_wrapping_keeps_x_inside_domain(self, jet_nondim):
        Lx = jet_nondim.domain["extents"]["Lx"]
        ics = np.array([[Lx - 0.01, 0.0]])
        t_vec = np.linspace(0.0, 0.2, 5)

        states = jet_nondim.integrate_trajectories(
            ics,
            t_vec,
            n_jobs=1,
            wrap_periodic=True,
        )

        assert np.all(states[:, :, 0] >= 0.0)
        assert np.all(states[:, :, 0] <= Lx)
        assert states[0, -1, 0] < 0.5


class TestABCFlow:
    @pytest.fixture()
    def abc(self):
        return ABCFlow()

    def test_velocity_shape(self, abc):
        v = abc.velocity(np.array([1.0, 2.0, 3.0]), t=0.0)
        assert v.shape == (3,)

    def test_velocity_not_zero(self, abc):
        v = abc.velocity(np.array([1.0, 2.0, 3.0]), t=0.0)
        assert np.linalg.norm(v) > 0

    def test_gradient_shape(self, abc):
        grad = abc.gradient(np.array([1.0, 2.0, 3.0]), t=0.0)
        assert grad.shape == (3, 3)

    def test_gradient_diagonal_zero(self, abc):
        """ABC gradient has zero diagonal (div-free, each component depends on 2 of 3 coords)."""
        grad = abc.gradient(np.array([1.0, 2.0, 3.0]), t=0.0)
        np.testing.assert_allclose(np.diag(grad), 0.0, atol=1e-15)

    def test_dim(self, abc):
        assert abc.dim == 3

    def test_name(self, abc):
        assert abc.name == "abc_flow"

    def test_default_parameters(self, abc):
        for key in ("A", "B", "C"):
            assert key in abc.parameters

    def test_integrate_trajectories(self, abc):
        ics = np.array([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])
        t_vec = np.linspace(0, 1, 10)
        states = abc.integrate_trajectories(ics, t_vec)
        assert states.shape == (2, 10, 3)

    def test_periodic_wrapping_keeps_all_coordinates_inside_domain(self, abc):
        upper = 2.0 * np.pi
        ics = np.array([[upper - 0.01, upper - 0.02, upper - 0.03]])
        t_vec = np.linspace(0.0, 1.0, 10)

        states = abc.integrate_trajectories(
            ics,
            t_vec,
            n_jobs=1,
            wrap_periodic=True,
        )

        assert np.all(states >= 0.0)
        assert np.all(states <= upper)

    def test_has_gradient(self, abc):
        assert abc.has_gradient


class TestRegistry:
    def test_double_gyre_registered(self):
        assert "double_gyre" in registered_flows()

    def test_bickley_jet_registered(self):
        assert "bickley_jet" in registered_flows()

    def test_abc_flow_registered(self):
        assert "abc_flow" in registered_flows()

    def test_get_double_gyre(self):
        cls = get_flow("double_gyre")
        assert cls is DoubleGyre

    def test_get_bickley_jet(self):
        cls = get_flow("bickley_jet")
        assert cls is BickleyJet

    def test_get_abc_flow(self):
        cls = get_flow("abc_flow")
        assert cls is ABCFlow
