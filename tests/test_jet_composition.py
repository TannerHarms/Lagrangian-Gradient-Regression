"""Jet algebra, and carrying it through a composition.

Composing only Jacobians throws away everything a higher-order fit paid for.
These tests check that the alternative is actually correct -- that the
truncated substitution reproduces the maps it claims to compose, that the
derivative conventions match the estimator the rest of the package already
uses, and that composing a Hessian over a horizon *helps* rather than
accumulating error, which is the finding the option exists for.
"""

from __future__ import annotations

import numpy as np
import pytest

from lgr.experimental.regression import PolynomialDeformationRegression
from lgr.flows.gyre import DoubleGyre
from scipy.spatial import cKDTree

from lgr.flows.integration import (
    compose_deformation,
    ftle_from_F,
    ftle_gradient,
    ftle_hessian,
    ftle_ridges,
    integrate_particles,
)
from lgr.regression import jets
from lgr.regression.batched import batched_polynomial_deformation

DIM = 2


# ---------------------------------------------------------------------------
# The algebra
# ---------------------------------------------------------------------------


def _random_jets(n=4, order=3, seed=0):
    rng = np.random.default_rng(seed)
    shape = (n, len(jets.jet_terms(DIM, order)), DIM)
    return rng.normal(size=shape) * 0.3, rng.normal(size=shape) * 0.3


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_identity_composes_to_nothing(order) -> None:
    """Both sides, because getting the argument order backwards is easy."""

    a, _ = _random_jets(order=order)
    identity = jets.identity_jet(a.shape[0], DIM, order)
    assert np.allclose(jets.compose(a, identity, DIM, order), a)
    assert np.allclose(jets.compose(identity, a, DIM, order), a)


@pytest.mark.parametrize("order", [2, 3, 4])
def test_composition_is_exact_through_the_truncation(order) -> None:
    """The real test of the substitution.

    A composed jet must agree with applying the two maps in turn, and the
    disagreement must be pure truncation -- so it has to fall as
    ``|z|^(order+1)``. A wrong expansion would leave a lower-order error that
    this scaling immediately exposes.
    """

    a, b = _random_jets(order=order)
    composed = jets.compose(b, a, DIM, order)
    rng = np.random.default_rng(5)

    # One set of directions, rescaled -- redrawing per scale would compare the
    # leading constant at different points and the ratio would wander for that
    # reason rather than for any reason about the algebra.
    direction = rng.normal(size=(a.shape[0], 150, DIM))
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)

    ratios = []
    for scale in (1.0e-2, 1.0e-3):
        z = direction * scale
        direct = jets.evaluate(b, jets.evaluate(a, z, DIM, order), DIM, order)
        through = jets.evaluate(composed, z, DIM, order)
        ratios.append(np.max(np.abs(direct - through)) / scale ** (order + 1))

    # A constant ratio across a decade of |z| means the leading error is
    # exactly one order above the truncation, which is the claim.
    assert ratios[0] == pytest.approx(ratios[1], rel=0.35), ratios


def test_composition_rejects_mismatched_shapes() -> None:
    a, _ = _random_jets(order=3)
    with pytest.raises(ValueError, match="terms"):
        jets.compose(a, a, DIM, 2)


# ---------------------------------------------------------------------------
# Conventions -- these have to match the estimator the package already ships
# ---------------------------------------------------------------------------


def _quadratic_sample(n=5, k=40, seed=3):
    rng = np.random.default_rng(seed)
    affine = np.array([[1.3, 0.42], [-0.24, 0.83]])
    hessian = np.zeros((2, 2, 2))
    hessian[0] = [[0.7, -0.3], [-0.3, 0.5]]
    hessian[1] = [[-0.2, 0.9], [0.9, 0.4]]
    dx0 = rng.normal(size=(n, k, DIM)) * 0.15
    dx1 = dx0 @ affine.T + 0.5 * np.einsum("mab,nka,nkb->nkm", hessian, dx0, dx0)
    return dx0, dx1, affine, hessian


def test_derivatives_recover_a_known_quadratic_map() -> None:
    dx0, dx1, affine, hessian = _quadratic_sample()
    step = batched_polynomial_deformation(dx0, dx1, order=2)
    physical = jets.descale(step["coefficients"], step["length_scale"], DIM, 2)
    derivatives = jets.to_derivatives(physical, DIM, 2)

    assert np.allclose(derivatives[1], affine[None], atol=1e-9)
    assert np.allclose(derivatives[2], hessian[None], atol=1e-9)
    # Symmetric in the derivative axes by construction, not by luck.
    assert np.allclose(derivatives[2], np.swapaxes(derivatives[2], 2, 3))


def test_derivative_conventions_match_the_reference_estimator() -> None:
    """Same F and same Hessian as the class the rest of the package uses.

    A factorial dropped here would be invisible in F and wrong in H.
    """

    dx0, dx1, _, _ = _quadratic_sample()
    step = batched_polynomial_deformation(dx0, dx1, order=2)
    physical = jets.descale(step["coefficients"], step["length_scale"], DIM, 2)
    derivatives = jets.to_derivatives(physical, DIM, 2)

    assert np.allclose(derivatives[1], step["F"], atol=1e-9)
    single = PolynomialDeformationRegression(order=2, regularization=0.0)(
        dx0[0].T, dx1[0].T
    )
    assert np.allclose(derivatives[2][0], single.hessian, atol=1e-9)


def test_descaling_is_not_optional() -> None:
    """The trap this guards is silent.

    Fits come back in scaled coordinates. A single ``1/h`` is right for the
    degree-1 block and wrong for every block above it, so skipping the rescale
    leaves F correct and the Hessian wrong -- which is exactly the kind of
    error that survives a casual check.
    """

    dx0, dx1, _, hessian = _quadratic_sample()
    step = batched_polynomial_deformation(dx0, dx1, order=2)
    raw = jets.to_derivatives(step["coefficients"], DIM, 2)
    assert not np.allclose(raw[2], hessian[None], atol=1e-6)


# ---------------------------------------------------------------------------
# Carrying it through a composition
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gyre_run():
    flow = DoubleGyre()
    rng = np.random.default_rng(11)
    x0 = np.column_stack([rng.uniform(0.35, 1.65, 400),
                          rng.uniform(0.12, 0.88, 400)])
    times = np.linspace(0.0, 6.0, 17)
    run = integrate_particles(flow, x0, times, with_variational=True,
                              rtol=1e-11, atol=1e-13)
    return flow, x0, times, run


def test_the_jet_cannot_improve_F(gyre_run) -> None:
    """Stated in the docs, so it had better be true.

    First derivatives compose using only first derivatives, so a composed jet
    has the same degree-1 part as a composed Jacobian -- bit for bit, since it
    is the same arithmetic in a different order.
    """

    _, _, times, run = gyre_run
    plain = compose_deformation(run.positions, times, order=2, k_neighbors=20)
    with_jet = compose_deformation(run.positions, times, order=2,
                                   k_neighbors=20, jet_order=2)
    assert np.allclose(plain.F, with_jet.F, equal_nan=True)
    assert np.allclose(with_jet.derivatives()[1], with_jet.F, equal_nan=True)


def test_jet_tracking_is_off_by_default(gyre_run) -> None:
    """Nobody pays for this who did not ask."""

    _, _, times, run = gyre_run
    plain = compose_deformation(run.positions, times, order=2, k_neighbors=20)
    assert plain.jet is None
    with pytest.raises(ValueError, match="jet_order"):
        plain.derivatives()


def test_jet_order_is_validated(gyre_run) -> None:
    _, _, times, run = gyre_run
    # The GP used to be rejected here. It is not any more -- its posterior mean
    # is a finite sum of kernels, so differentiating it to any order was always
    # a matter of writing the kernel derivatives down.
    with pytest.raises(ValueError, match="through degree 3"):
        compose_deformation(run.positions, times, model="gp", k_neighbors=20,
                            jet_order=4)
    with pytest.raises(ValueError, match="at least that"):
        compose_deformation(run.positions, times, order=1, k_neighbors=20,
                            jet_order=2)
    with pytest.raises(ValueError, match="at least 1"):
        compose_deformation(run.positions, times, k_neighbors=20, jet_order=0)


def test_third_order_jets_compose_too(gyre_run) -> None:
    """The algebra is generic; only the fit's degree bounds what is available."""

    _, _, times, run = gyre_run
    composed = compose_deformation(run.positions, times, order=3,
                                   k_neighbors=30, jet_order=3)
    derivatives = composed.derivatives()
    assert set(derivatives) == {1, 2, 3}
    assert derivatives[3].shape == (run.positions.shape[0], 2, 2, 2, 2)
    ok = composed.valid
    assert ok.sum() > 0.9 * ok.size
    assert np.all(np.isfinite(derivatives[3][ok]))
    # Fully symmetric in the three derivative axes.
    third = derivatives[3][ok]
    assert np.allclose(third, np.swapaxes(third, 2, 3))
    assert np.allclose(third, np.swapaxes(third, 3, 4))


@pytest.fixture(scope="module")
def gyre_truth(gyre_run):
    """Exact ``D^2 Phi`` and ``grad sigma``, by central differences.

    The variational solve is exact to the ODE tolerance, so differencing it
    gives a reference far below any estimator error here. Computed once --
    it costs four extra integrations.
    """

    flow, x0, times, _ = gyre_run
    delta = 1.0e-4
    horizon = float(times[-1])
    hessian = np.zeros((len(x0), 2, 2, 2))
    gradient = np.zeros((len(x0), 2))
    for axis in range(2):
        shift = np.zeros(2)
        shift[axis] = delta
        plus = integrate_particles(flow, x0 + shift, times, with_variational=True,
                                   rtol=1e-11, atol=1e-13).reference_F
        minus = integrate_particles(flow, x0 - shift, times, with_variational=True,
                                    rtol=1e-11, atol=1e-13).reference_F
        hessian[:, :, :, axis] = (plus - minus) / (2.0 * delta)
        gradient[:, axis] = (
            (ftle_from_F(plus, horizon) - ftle_from_F(minus, horizon))
            / (2.0 * delta)
        )
    return hessian, gradient


def test_composing_the_hessian_beats_one_shot(gyre_run, gyre_truth) -> None:
    """The finding the whole option exists for.

    The worry was that Hessians -- noisier than Jacobians to begin with --
    would accumulate error over a composition until they were useless. They do
    the opposite: composition helps the Hessian for the same reason it helps
    the Jacobian, by keeping each neighbourhood compact enough for the local
    fit to hold. One long interval is the thing that fails.
    """

    _, _, times, run = gyre_run
    truth, _ = gyre_truth

    def error(estimate, valid):
        n = truth.shape[0]
        num = np.linalg.norm((estimate - truth).reshape(n, -1), axis=1)
        den = np.linalg.norm(truth.reshape(n, -1), axis=1)
        return np.nanmedian(np.where(valid, num / den, np.nan))

    one_shot = compose_deformation(run.positions, times, order=2,
                                   k_neighbors=20, stride=16, jet_order=2)
    composed = compose_deformation(run.positions, times, order=2,
                                   k_neighbors=20, stride=1, jet_order=2)
    assert one_shot.step_count == 1 and composed.step_count == 16

    one_shot_error = error(one_shot.derivatives()[2], one_shot.valid)
    composed_error = error(composed.derivatives()[2], composed.valid)
    assert composed_error < one_shot_error, (
        f"composition made the Hessian worse: {composed_error:.3g} "
        f"against {one_shot_error:.3g} for a single interval"
    )
    # Not merely better -- usable. A Hessian this far off would not support
    # anything downstream.
    assert composed_error < 0.25, composed_error


# ---------------------------------------------------------------------------
# What the Hessian is for
# ---------------------------------------------------------------------------


def test_the_gradient_formula_is_exact(gyre_run, gyre_truth) -> None:
    """Fed exact inputs, the analytic gradient must reproduce the FTLE field.

    This separates the algebra from the estimation. If the eigenvalue
    perturbation, the index order, or the factor of two were wrong, this fails
    on inputs that have no error in them at all.
    """

    _, _, times, run = gyre_run
    hessian, gradient = gyre_truth
    analytic = ftle_gradient(run.reference_F, hessian, float(times[-1]))

    scale = float(np.nanmedian(np.linalg.norm(gradient, axis=1)))
    error = np.linalg.norm(analytic - gradient, axis=1)
    # The floor here is the central-difference reference itself, not the
    # formula.
    assert np.nanmedian(error) / scale < 1e-4


def test_the_gradient_survives_the_estimator(gyre_run, gyre_truth) -> None:
    """And from scattered tracers, with no grid anywhere in the calculation.

    Direction is asserted harder than magnitude because that is what ridge
    extraction consumes.
    """

    _, _, times, run = gyre_run
    _, gradient = gyre_truth
    composed = compose_deformation(run.positions, times, order=3,
                                   k_neighbors=30, jet_order=2)
    derivatives = composed.derivatives()
    estimate = ftle_gradient(derivatives[1], derivatives[2], float(times[-1]))

    ok = np.isfinite(estimate).all(axis=1) & np.isfinite(gradient).all(axis=1)
    assert ok.sum() > 0.9 * ok.size

    cosine = (np.sum(estimate[ok] * gradient[ok], axis=1)
              / (np.linalg.norm(estimate[ok], axis=1)
                 * np.linalg.norm(gradient[ok], axis=1)))
    assert np.nanmedian(cosine) > 0.99

    scale = float(np.nanmedian(np.linalg.norm(gradient[ok], axis=1)))
    error = np.linalg.norm(estimate[ok] - gradient[ok], axis=1)
    assert np.nanmedian(error) / scale < 0.1


def test_the_gradient_refuses_a_degenerate_eigenvalue() -> None:
    """Isotropic stretching has no leading eigenvector, so no gradient.

    The perturbation formula assumes a simple eigenvalue. Where the two
    Cauchy-Green eigenvalues coincide it would return a number derived from an
    arbitrary choice of eigenvector, which is worse than returning nothing.
    """

    F = np.eye(2)[None].repeat(3, axis=0) * 2.0     # C = 4I, fully degenerate
    hessian = np.ones((3, 2, 2, 2))
    assert np.all(np.isnan(ftle_gradient(F, hessian, 1.0)))

    # A clearly anisotropic F does produce one, so the guard is not vacuous.
    F_anisotropic = np.array([[[3.0, 0.0], [0.0, 0.5]]])
    assert np.all(np.isfinite(
        ftle_gradient(F_anisotropic, np.ones((1, 2, 2, 2)), 1.0)))


def test_the_gradient_validates_its_shapes() -> None:
    with pytest.raises(ValueError, match="hessian must be"):
        ftle_gradient(np.eye(2)[None], np.ones((1, 2, 2)), 1.0)


def test_the_ftle_hessian_matches_a_differenced_field(gyre_run) -> None:
    """From the composed 3-jet, against the field it is meant to replace."""

    flow, x0, times, run = gyre_run
    horizon = float(times[-1])
    delta = 3.0e-3

    def sigma(offset):
        shifted = x0 + delta * np.asarray(offset, dtype=float)
        return ftle_from_F(
            integrate_particles(flow, shifted, np.array([0.0, horizon]),
                                with_variational=True, rtol=1e-12,
                                atol=1e-14).reference_F,
            horizon,
        )

    centre = sigma((0, 0))
    s = {(a, b): sigma((a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1)
         if (a, b) != (0, 0)}
    truth = np.zeros((len(x0), 2, 2))
    truth[:, 0, 0] = (s[(1, 0)] - 2 * centre + s[(-1, 0)]) / delta ** 2
    truth[:, 1, 1] = (s[(0, 1)] - 2 * centre + s[(0, -1)]) / delta ** 2
    mixed = (s[(1, 1)] - s[(1, -1)] - s[(-1, 1)] + s[(-1, -1)]) / (4 * delta ** 2)
    truth[:, 0, 1] = truth[:, 1, 0] = mixed

    composed = compose_deformation(run.positions, times, order=4,
                                   k_neighbors=45, jet_order=3)
    D = composed.derivatives()
    estimate = ftle_hessian(D[1], D[2], D[3], horizon)

    ok = np.all(np.isfinite(estimate.reshape(-1, 4)), axis=1)
    assert ok.sum() > 0.8 * ok.size
    # Symmetric by construction, and it must stay that way.
    assert np.allclose(estimate[ok], np.swapaxes(estimate[ok], 1, 2))

    scale = float(np.nanmedian(np.linalg.norm(truth.reshape(-1, 4), axis=1)))
    error = np.linalg.norm((estimate - truth).reshape(-1, 4), axis=1)
    assert np.nanmedian(error[ok]) / scale < 0.2


def _synthetic_jet(n=200, dim=2, seed=0):
    """A random but *consistent* jet: H and T symmetric in their derivative axes.

    T must be averaged over all six permutations. Sequential pairwise swaps do
    not commute -- the last undoes part of the previous -- and a check built on
    such a tensor reports a spurious 8% error against correct code.
    """

    import itertools

    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, dim, dim)) + np.eye(dim) * 2.0
    H = rng.normal(size=(n, dim, dim, dim)) * 0.3
    H = 0.5 * (H + np.swapaxes(H, 2, 3))
    raw = rng.normal(size=(n, dim, dim, dim, dim)) * 0.1
    third = sum(
        np.transpose(raw, (0, 1) + tuple(2 + i for i in perm))
        for perm in itertools.permutations(range(3))
    ) / 6.0
    return F, H, third


def test_the_gradient_has_its_compact_form() -> None:
    """`grad_k sigma = (F xi) . ((d_k F) xi) / (T |F xi|^2)`.

    An independent route to the same number: it uses the envelope theorem
    rather than assembling dC, so it would not share a mistake with the
    implementation. Also the clearest statement of what H is doing here --
    `d_k F` *is* H, and there is no other way to say how the stretched
    direction's image changes as you step sideways.
    """

    F, H, _ = _synthetic_jet()
    horizon = 3.0
    C = np.einsum("nki,nkj->nij", F, F)
    values, vectors = np.linalg.eigh(C)
    xi = vectors[:, :, -1]

    image = np.einsum("nmj,nj->nm", F, xi)                  # F xi
    assert np.allclose(values[:, -1], np.sum(image ** 2, axis=1))

    rate = np.einsum("nmik,ni->nmk", H, xi)                 # (d_k F) xi
    compact = (np.einsum("nm,nmk->nk", image, rate)
               / (horizon * values[:, -1])[:, None])
    assert np.allclose(compact, ftle_gradient(F, H, horizon), atol=1e-12)


def test_the_third_order_tensor_enters_exactly_once() -> None:
    """`xi^T C_,kl xi = 2[(F xi).(T:xi) + (H:xi).(H:xi)]`.

    The decomposition that makes T visible. With `u = F xi` and `lambda =
    |u|^2`, the second derivative is just the product rule on a squared
    length, and `u_,kl` is `T` contracted with `xi`. Each tensor is used at
    exactly the order it is needed, and no rearrangement removes T.
    """

    from lgr.flows.integration import _cauchy_green_derivatives

    F, H, third = _synthetic_jet(seed=2)
    C = np.einsum("nki,nkj->nij", F, F)
    xi = np.linalg.eigh(C)[1][:, :, -1]
    _, d2C = _cauchy_green_derivatives(F, H, third)

    image = np.einsum("nmj,nj->nm", F, xi)                  # u
    rate = np.einsum("nmik,ni->nmk", H, xi)                 # u_,k
    curve = np.einsum("nmikl,ni->nmkl", third, xi)          # u_,kl

    exact = np.einsum("ni,nijkl,nj->nkl", xi, d2C, xi)
    compact = 2.0 * (np.einsum("nm,nmkl->nkl", image, curve)
                     + np.einsum("nmk,nml->nkl", rate, rate))
    assert np.allclose(exact, compact, atol=1e-12)


def test_dropping_the_third_order_tensor_breaks_the_hessian() -> None:
    """T looks droppable from term sizes alone. It is not.

    On the double gyre the T term is *smaller* than the H term, but the two
    partly cancel, so T carries most of their sum. Zeroing it must therefore
    do real damage -- if this ever stops failing, the H and T contributions
    have stopped cancelling and the claim in the derivation note needs
    revisiting.
    """

    F, H, third = _synthetic_jet(seed=7)
    horizon = 3.0
    full = ftle_hessian(F, H, third, horizon)
    without = ftle_hessian(F, H, np.zeros_like(third), horizon)

    ok = (np.all(np.isfinite(full.reshape(len(F), -1)), axis=1)
          & np.all(np.isfinite(without.reshape(len(F), -1)), axis=1))
    change = (np.linalg.norm((full - without).reshape(len(F), -1), axis=1)
              / np.linalg.norm(full.reshape(len(F), -1), axis=1))
    assert np.median(change[ok]) > 0.25, np.median(change[ok])


def test_the_ftle_hessian_is_the_gradient_differentiated() -> None:
    """The two functions must be consistent with each other, exactly.

    Built on an analytic `F(x)` whose derivatives are H and T by construction,
    so differentiating `ftle_gradient` numerically gives what `ftle_hessian`
    should return, with no flow integration in the way.
    """

    F, H, third = _synthetic_jet()
    horizon, eps = 3.0, 1.0e-5
    dim = F.shape[-1]
    unit = np.eye(dim)

    def F_at(x):
        return (F + np.einsum("nmik,k->nmi", H, x)
                + 0.5 * np.einsum("nmikl,k,l->nmi", third, x, x))

    numeric = np.zeros((F.shape[0], dim, dim))
    for axis in range(dim):
        step = eps * unit[axis]
        plus = ftle_gradient(F_at(step),
                             H + np.einsum("nmikl,l->nmik", third, step), horizon)
        minus = ftle_gradient(F_at(-step),
                              H - np.einsum("nmikl,l->nmik", third, step), horizon)
        numeric[:, :, axis] = (plus - minus) / (2.0 * eps)
    numeric = 0.5 * (numeric + np.swapaxes(numeric, 1, 2))

    analytic = ftle_hessian(F, H, third, horizon)
    error = np.linalg.norm((analytic - numeric).reshape(len(F), -1), axis=1)
    scale = np.linalg.norm(numeric.reshape(len(F), -1), axis=1)
    assert np.median(error / scale) < 1e-6


def test_the_ftle_hessian_validates_its_shapes() -> None:
    with pytest.raises(ValueError, match="third must be"):
        ftle_hessian(np.eye(2)[None], np.ones((1, 2, 2, 2)),
                     np.ones((1, 2, 2, 2)), 1.0)


def test_ridges_find_a_crest_that_is_known(  # noqa: D401
) -> None:
    """A controlled field with one ridge, so the answer is not in doubt.

    ``sigma = exp(-(x-c)^2 / 2s^2)`` has a single ridge along ``x = c``,
    running in ``y``. Detections must land on it.
    """

    rng = np.random.default_rng(4)
    points = rng.uniform(0.0, 1.0, size=(2500, 2))
    centre, width = 0.5, 0.08
    offset = points[:, 0] - centre
    sigma = np.exp(-(offset ** 2) / (2 * width ** 2))

    curvature = np.zeros((points.shape[0], 2, 2))
    curvature[:, 0, 0] = sigma * (offset ** 2 / width ** 4 - 1.0 / width ** 2)

    found = ftle_ridges(points, sigma, curvature)["is_ridge"]
    assert found.sum() > 20, found.sum()
    # Every detection is on the crest, within the sampling resolution.
    spacing = np.median(cKDTree(points).query(points, k=2)[0][:, 1])
    assert np.max(np.abs(points[found, 0] - centre)) < 4.0 * spacing
    # And they span the ridge rather than clustering at one end.
    assert np.ptp(points[found, 1]) > 0.6


def test_a_tolerance_test_would_have_failed_here() -> None:
    """Why the detector is a local-max test and not ``|grad.n| < tol``.

    On the same field, asking which scattered points sit within a tolerance of
    the crest line finds almost nothing, because a ridge is measure zero. This
    records the reason for the design rather than leaving it as a comment.
    """

    rng = np.random.default_rng(4)
    points = rng.uniform(0.0, 1.0, size=(2500, 2))
    centre, width = 0.5, 0.08
    offset = points[:, 0] - centre
    sigma = np.exp(-(offset ** 2) / (2 * width ** 2))
    gradient = np.column_stack([-offset / width ** 2 * sigma,
                                np.zeros_like(sigma)])

    # The normal is e_x here, so the alignment is |grad_x| / |grad| == 1
    # everywhere the gradient is non-zero: no tolerance selects the crest.
    alignment = np.abs(gradient[:, 0]) / np.maximum(
        np.linalg.norm(gradient, axis=1), 1e-300)
    assert np.nanmedian(alignment) > 0.99

    curvature = np.zeros((points.shape[0], 2, 2))
    curvature[:, 0, 0] = sigma * (offset ** 2 / width ** 4 - 1.0 / width ** 2)
    assert ftle_ridges(points, sigma, curvature)["is_ridge"].sum() > 20


# ---------------------------------------------------------------------------
# The GP can supply a jet too
# ---------------------------------------------------------------------------


def test_gp_kernel_derivatives_match_finite_differences() -> None:
    """The analytic kernel derivatives at the origin, against the anchored
    kernel they claim to differentiate.

    `kappa(z, c) = k(z, c) - k(z, 0)`; the anchor term contributes only at even
    orders, since a radial kernel's odd derivatives vanish at its own centre.
    """

    from lgr.regression.batched import (
        _kernel_d1_at_zero,
        _kernel_d2_at_zero,
        _kernel_d3_at_zero,
    )

    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 7, 2)) * 0.6
    ell, variance = 0.8, 1.3
    profile = dict(kernel_length_scale=ell, signal_variance=variance)

    def kappa(z):
        offset = np.sum((z[None, None, :] - centers) ** 2, axis=-1)
        return (variance * np.exp(-offset / (2 * ell ** 2))
                - variance * np.exp(-np.sum(z ** 2) / (2 * ell ** 2)))

    unit, eps = np.eye(2), 1.0e-4
    d1 = np.stack([(kappa(eps * unit[a]) - kappa(-eps * unit[a])) / (2 * eps)
                   for a in range(2)], axis=-1)
    assert np.allclose(_kernel_d1_at_zero("rbf", centers, **profile), d1, atol=1e-7)

    d2 = np.zeros((3, 7, 2, 2))
    for a in range(2):
        for b in range(2):
            ea, eb = eps * unit[a], eps * unit[b]
            d2[..., a, b] = (kappa(ea + eb) - kappa(ea - eb)
                             - kappa(-ea + eb) + kappa(-ea - eb)) / (4 * eps ** 2)
    assert np.allclose(_kernel_d2_at_zero("rbf", centers, **profile), d2, atol=1e-6)

    third = _kernel_d3_at_zero("rbf", centers, **profile)
    assert all(np.allclose(third, np.swapaxes(third, i, j))
               for i, j in ((2, 3), (3, 4), (2, 4)))


def test_non_smooth_kernels_refuse_higher_derivatives() -> None:
    """A smoothness limit, not an omission: Matern nu is ceil(nu)-1 times
    differentiable, so matern32 has one derivative and matern52 two."""

    from lgr.regression.batched import _kernel_d2_at_zero, _kernel_d3_at_zero

    centers = np.zeros((1, 4, 2)) + 0.3
    profile = dict(kernel_length_scale=1.0, signal_variance=1.0)
    for fn in (_kernel_d2_at_zero, _kernel_d3_at_zero):
        with pytest.raises(NotImplementedError, match="squared"):
            fn("matern32", centers, **profile)


def test_gp_composes_a_jet(gyre_run) -> None:
    """Both GP paths now carry H and T through the composition.

    A GP has no coefficient vector, so its jet comes from differentiating the
    posterior mean and converting; this checks the conversion survives a real
    composition rather than only a single fit.
    """

    _, _, times, run = gyre_run
    for kwargs in (dict(model="gp"), dict(model="optimized_gp")):
        composed = compose_deformation(run.positions, times, k_neighbors=30,
                                       jet_order=3, **kwargs)
        derivatives = composed.derivatives()
        assert set(derivatives) == {1, 2, 3}
        ok = composed.valid
        assert ok.sum() > 0.9 * ok.size
        assert np.allclose(derivatives[1], composed.F, equal_nan=True)
        third = derivatives[3][ok]
        assert np.all(np.isfinite(third))
        assert np.allclose(third, np.swapaxes(third, 2, 3))


def test_a_polynomial_library_still_needs_its_degree(gyre_run) -> None:
    """Closing the GP gap does not close this one, and should not.

    A degree-2 library has no cubic terms to differentiate; that is what the
    estimator *is*, not a missing implementation.
    """

    _, _, times, run = gyre_run
    with pytest.raises(ValueError, match="no terms above its own degree"):
        compose_deformation(run.positions, times, order=2, k_neighbors=20,
                            jet_order=3)


def test_composition_accepts_a_spatial_weight_kernel(gyre_run) -> None:
    """Weighting must reach the per-step fits, not stop at the batched layer.

    The estimator of section 2 carries a weight matrix and section 3
    generalizes it, so a composition that cannot be weighted would be a
    different estimator from the one the paper describes. Down-weighting
    distant neighbours has to change the answer, and a bandwidth small
    enough to starve every fit has to fail loudly rather than silently
    return the unweighted result.
    """

    _, _, times, run = gyre_run

    plain = compose_deformation(run.positions, times, order=2,
                                k_neighbors=20, stride=4)
    weighted = compose_deformation(run.positions, times, order=2,
                                   k_neighbors=20, stride=4,
                                   weight_kernel="gaussian", bandwidth=1.0)

    both = plain.valid & weighted.valid
    assert both.sum() > 0
    assert not np.allclose(plain.F[both], weighted.F[both]), (
        "the weight kernel never reached the per-step regression"
    )
    # Still a deformation gradient, not garbage: same order of magnitude.
    assert np.allclose(plain.F[both], weighted.F[both], rtol=0.5, atol=0.5)

    starved = compose_deformation(run.positions, times, order=2,
                                  k_neighbors=20, stride=4,
                                  weight_kernel="epanechnikov",
                                  bandwidth=1e-3)
    assert starved.valid.sum() < both.sum(), (
        "a bandwidth below the cloud radius should invalidate fits, not pass"
    )
