"""The anchored GP's prior mean: zero, identity, linear, quadratic.

The polynomial priors exist for two reasons, and each has a test here: on a
map of their own degree they are exact where the identity is biased, and
they keep the estimator frame-equivariant under a *time-dependent* rotation,
which the identity mean does not.
"""

from __future__ import annotations

import numpy as np
import pytest

from lgr.experimental.regression import AnchoredGPDeformationRegression
from lgr.regression.batched import (
    PRIOR_MEANS,
    batched_anchored_gp_deformation,
    batched_optimized_gp_deformation,
)

A = np.array([[1.3, 0.4], [-0.2, 0.8]])
H_TRUE = np.zeros((2, 2, 2))
H_TRUE[0] = [[1.2, -0.3], [-0.3, 0.0]]
H_TRUE[1] = [[0.0, -0.2], [-0.2, 1.0]]


def quadratic_map(X: np.ndarray) -> np.ndarray:
    """``A x + q(x)`` with the Hessian ``H_TRUE``; exactly quadratic."""

    x, y = X[..., 0], X[..., 1]
    q = np.stack([0.6 * x**2 - 0.3 * x * y, 0.5 * y**2 - 0.2 * x * y], axis=-1)
    return X @ A.T + q


def rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _clouds(seed: int = 3, n: int = 6, k: int = 16, scale: float = 0.3):
    rng = np.random.default_rng(seed)
    X0 = rng.normal(size=(n, k, 2)) * scale
    return X0, quadratic_map(X0)


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / np.abs(b).max())


@pytest.mark.parametrize("prior", PRIOR_MEANS)
def test_batched_matches_reference_for_every_prior(prior: str) -> None:
    X0, X1 = _clouds()
    batched = batched_anchored_gp_deformation(
        X0, X1, prior_mean=prior, jet_order=2, ridge=1e-8,
        weight_kernel="gaussian", bandwidth=1.5,
    )
    reference = AnchoredGPDeformationRegression(
        regularization=1e-8, prior_mean=prior, weights="gaussian",
        bandwidth=1.5, compute_uncertainty=False,
    )
    fits = [reference(X0[i].T, X1[i].T) for i in range(X0.shape[0])]
    assert all(fit.valid for fit in fits)
    assert batched["valid"].all()
    np.testing.assert_allclose(batched["F"], np.stack([f.F for f in fits]),
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(batched["hessian"], np.stack([f.hessian for f in fits]),
                               rtol=0, atol=1e-10)


def test_quadratic_prior_is_exact_on_a_quadratic_map() -> None:
    X0, X1 = _clouds()
    fit = batched_anchored_gp_deformation(X0, X1, prior_mean="quadratic", jet_order=2)
    assert fit["valid"].all()
    assert _rel(fit["F"], np.broadcast_to(A, fit["F"].shape)) < 1e-12
    assert _rel(fit["hessian"], np.broadcast_to(H_TRUE, fit["hessian"].shape)) < 1e-12


def test_polynomial_priors_reduce_the_bias_in_order() -> None:
    """On a nonlinear map the bias falls zero > identity > linear > quadratic."""

    X0, X1 = _clouds()
    errors = {}
    for prior in PRIOR_MEANS:
        fit = batched_anchored_gp_deformation(X0, X1, prior_mean=prior)
        errors[prior] = np.median(np.linalg.norm(fit["F"] - A, axis=(1, 2)))
    assert errors["zero"] > errors["identity"] > errors["linear"] > errors["quadratic"]


def test_linear_prior_is_exact_on_a_linear_map() -> None:
    """The bias the identity mean leaves on a linear flow is gone."""

    rng = np.random.default_rng(5)
    X0 = rng.normal(size=(8, 15, 2)) * 0.3
    X1 = X0 @ A.T
    identity = batched_anchored_gp_deformation(X0, X1, prior_mean="identity")
    linear = batched_anchored_gp_deformation(X0, X1, prior_mean="linear")
    assert _rel(linear["F"], np.broadcast_to(A, linear["F"].shape)) < 1e-12
    assert _rel(identity["F"], np.broadcast_to(A, identity["F"].shape)) > 1e-4


@pytest.mark.parametrize("prior", PRIOR_MEANS)
def test_equivariance_under_a_fixed_rotation(prior: str) -> None:
    X0, X1 = _clouds()
    Q = rotation(0.7)
    base = batched_anchored_gp_deformation(X0, X1, prior_mean=prior, jet_order=2, ridge=1e-6)
    rotated = batched_anchored_gp_deformation(
        X0 @ Q.T, X1 @ Q.T, prior_mean=prior, jet_order=2, ridge=1e-6
    )
    expected_F = np.einsum("ma,nab,ib->nmi", Q, base["F"], Q)
    expected_H = np.einsum("ma,nabc,ib,jc->nmij", Q, base["hessian"], Q, Q)
    assert _rel(rotated["F"], expected_F) < 1e-9
    assert _rel(rotated["hessian"], expected_H) < 1e-9


def test_time_dependent_rotation_leaks_only_through_the_identity_prior() -> None:
    """Q(t) != Q(t_0): the identity in one frame is Q(t) Q(t_0)^T in the other.

    The zero and polynomial priors transform as two-point objects and stay
    exact; the identity prior does not, and the departure is O(1e-2) on F and
    O(1e-1) on the Hessian for rotations half a radian apart.
    """

    X0, X1 = _clouds()
    Q0, Qt = rotation(0.2), rotation(0.7)
    departures = {}
    for prior in PRIOR_MEANS:
        base = batched_anchored_gp_deformation(X0, X1, prior_mean=prior, jet_order=2, ridge=1e-6)
        rotated = batched_anchored_gp_deformation(
            X0 @ Q0.T, X1 @ Qt.T, prior_mean=prior, jet_order=2, ridge=1e-6
        )
        expected_F = np.einsum("ma,nab,ib->nmi", Qt, base["F"], Q0)
        expected_H = np.einsum("ma,nabc,ib,jc->nmij", Qt, base["hessian"], Q0, Q0)
        departures[prior] = (_rel(rotated["F"], expected_F), _rel(rotated["hessian"], expected_H))
    for prior in ("zero", "linear", "quadratic"):
        assert departures[prior][0] < 1e-9, prior
        assert departures[prior][1] < 1e-9, prior
    assert departures["identity"][0] > 1e-3
    assert departures["identity"][1] > 1e-2


def test_reference_predict_includes_the_polynomial_prior() -> None:
    X0, X1 = _clouds()
    fit = AnchoredGPDeformationRegression(
        regularization=1e-8, prior_mean="quadratic", compute_uncertainty=False
    )(X0[0].T, X1[0].T)
    z = np.random.default_rng(9).normal(size=(5, 2)) * 0.2
    assert _rel(fit.predict(z), quadratic_map(z)) < 1e-10


@pytest.mark.parametrize("prior", ("linear", "quadratic"))
def test_optimized_gp_accepts_polynomial_priors(prior: str) -> None:
    X0, X1 = _clouds()
    fit = batched_optimized_gp_deformation(X0, X1, prior_mean=prior, jet_order=2)
    assert fit["valid"].all()
    tolerance = 1e-10 if prior == "quadratic" else 5e-2
    assert _rel(fit["F"], np.broadcast_to(A, fit["F"].shape)) < tolerance


def test_prior_that_the_neighbourhood_cannot_support_is_invalid() -> None:
    """Five neighbours cannot fit six quadratic terms: invalid, not a fallback."""

    X0, X1 = _clouds(k=5)
    fit = batched_anchored_gp_deformation(X0, X1, prior_mean="quadratic")
    assert not fit["valid"].any()
    reference = AnchoredGPDeformationRegression(
        prior_mean="quadratic", compute_uncertainty=False
    )(X0[0].T, X1[0].T)
    assert not reference.valid
    assert reference.metadata["reason"] == "insufficient_neighbors_for_prior"


def test_unknown_prior_is_rejected() -> None:
    X0, X1 = _clouds()
    with pytest.raises(ValueError, match="prior_mean"):
        batched_anchored_gp_deformation(X0, X1, prior_mean="cubic")
    with pytest.raises(ValueError, match="prior_mean"):
        AnchoredGPDeformationRegression(prior_mean="cubic")
