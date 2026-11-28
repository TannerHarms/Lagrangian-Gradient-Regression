"""LAVD reconstructed from trajectories alone.

FTLE needs only the composed Jacobian, so it was reachable already. LAVD is a
*rotation* diagnostic: it needs the antisymmetric part of every step, and it
divides by the step length to get there. That makes it a genuinely different
test of the same estimators -- and a much less forgiving one, because an error
`eps` in a step Jacobian becomes an error `eps/dt` in the vorticity.

These tests use the double gyre, whose vorticity is analytic, so the reference
side is exact and any disagreement belongs to the estimator.
"""

from __future__ import annotations

import numpy as np
import pytest

from lgr.flows import DoubleGyre
from lgr.flows.integration import (
    compose_deformation,
    integrate_particles,
    lavd_from_vorticity,
    reference_vorticity,
)


@pytest.fixture(scope="module")
def scene():
    flow = DoubleGyre()
    rng = np.random.default_rng(0)
    x0 = np.column_stack([
        rng.uniform(0.05, 1.95, 900),
        rng.uniform(0.05, 0.95, 900),
    ])
    times = np.linspace(0.0, 6.0, 25)
    integrated = integrate_particles(flow, x0, times, with_variational=True)
    return {"flow": flow, "x0": x0, "times": times,
            "positions": integrated.positions}


# ---------------------------------------------------------------------------
# The reference side
# ---------------------------------------------------------------------------


def test_reference_vorticity_has_one_column_per_interval(scene) -> None:
    """Off-by-one here would silently misalign LAVD's time weighting."""

    vorticity = reference_vorticity(scene["flow"], scene["positions"], scene["times"])
    assert vorticity.shape == (scene["x0"].shape[0], scene["times"].size - 1)


def test_lavd_rejects_mismatched_endpoints(scene) -> None:
    vorticity = reference_vorticity(scene["flow"], scene["positions"], scene["times"])
    with pytest.raises(ValueError, match="interval endpoints"):
        lavd_from_vorticity(vorticity, scene["times"][:-1])


def test_lavd_of_a_uniformly_rotating_set_is_zero() -> None:
    """LAVD measures deviation from the mean, so uniform rotation is zero.

    This is the property that makes LAVD pick out coherent eddies rather than
    the background rotation of the whole field.
    """

    vorticity = np.full((50, 12), 2.3)
    times = np.linspace(0.0, 3.0, 13)
    assert lavd_from_vorticity(vorticity, times) == pytest.approx(0.0, abs=1e-12)


def test_lavd_is_the_time_integral_of_the_deviation() -> None:
    """Haller's definition, against a hand-computed case with unequal steps.

    No time normalisation by default: the paper's (2.16) is the integral.
    ``time_average=True`` divides by the covered window instead.
    """

    # Two particles, two steps. Spatial means are 1.0 and 4.0.
    vorticity = np.array([[0.0, 3.0], [2.0, 5.0]])
    times = np.array([0.0, 1.0, 4.0])          # steps of 1 and 3
    integral = 1.0 * 1.0 + 3.0 * 1.0           # |dev| = 1 at every entry
    assert lavd_from_vorticity(vorticity, times) == pytest.approx([integral] * 2)
    assert lavd_from_vorticity(vorticity, times, time_average=True) \
        == pytest.approx([integral / 4.0] * 2)


def test_time_average_flag_reaches_the_derivatives() -> None:
    """Gradient and Hessian must be of the same field as the value.

    With the flag the derivatives divide by the covered time exactly as the
    value does, so ``time_average`` changes all three by the same factor.
    """

    from lgr.flows.integration import lavd_gradient, lavd_hessian

    rng = np.random.default_rng(0)
    n, steps, d = 12, 5, 2
    vorticity = rng.normal(size=(n, steps))
    gradient = rng.normal(size=(n, steps, d))
    hessian = rng.normal(size=(n, steps, d, d))
    hessian = 0.5 * (hessian + np.swapaxes(hessian, 2, 3))
    times = np.array([0.0, 0.5, 1.5, 2.0, 3.5, 4.0])
    T = times[-1] - times[0]

    g_int = lavd_gradient(vorticity, gradient, times, centre="mean")
    g_avg = lavd_gradient(vorticity, gradient, times, centre="mean", time_average=True)
    h_int = lavd_hessian(vorticity, hessian, times, centre="mean")
    h_avg = lavd_hessian(vorticity, hessian, times, centre="mean", time_average=True)
    np.testing.assert_allclose(g_avg * T, g_int)
    np.testing.assert_allclose(h_avg * T, h_int)


def test_all_nan_particle_is_nan_not_zero() -> None:
    """A failed estimate must not read as 'irrotational'."""

    vorticity = np.array([[np.nan, np.nan], [1.0, 3.0]])
    lavd = lavd_from_vorticity(vorticity, np.array([0.0, 1.0, 2.0]))
    assert np.isnan(lavd[0])
    assert np.isfinite(lavd[1])


# ---------------------------------------------------------------------------
# The estimator side
# ---------------------------------------------------------------------------


def test_composed_vorticity_lines_up_with_its_step_times(scene) -> None:
    composed = compose_deformation(
        scene["positions"], scene["times"], order=2, k_neighbors=20,
        with_vorticity=True,
    )
    assert composed.vorticity.shape[1] == composed.step_times.size - 1
    assert composed.step_times[0] == scene["times"][0]
    assert composed.step_times[-1] == scene["times"][-1]


def test_vorticity_is_opt_in(scene) -> None:
    """The default path must not pay for it."""

    composed = compose_deformation(
        scene["positions"], scene["times"], order=2, k_neighbors=20
    )
    assert composed.vorticity is None


def test_raising_the_order_improves_lavd(scene) -> None:
    """The paper's claim, on the diagnostic that is hardest on the estimator.

    Measured on the double gyre: median relative LAVD error falls roughly
    5% -> 2.6% -> 1.1% across p = 1, 2, 4 with correlation reaching 0.9998.
    Asserted as an ordering plus loose bounds so it tracks the behaviour
    rather than the exact numbers.
    """

    reference = lavd_from_vorticity(
        reference_vorticity(scene["flow"], scene["positions"], scene["times"]),
        scene["times"],
    )
    errors = {}
    for order in (1, 2, 4):
        composed = compose_deformation(
            scene["positions"], scene["times"], order=order, k_neighbors=20,
            with_vorticity=True,
        )
        lavd = lavd_from_vorticity(composed.vorticity, composed.step_times)
        ok = np.isfinite(lavd) & np.isfinite(reference)
        assert ok.sum() > 0.9 * reference.size
        errors[order] = float(
            np.median(np.abs(lavd[ok] - reference[ok])) / np.median(np.abs(reference[ok]))
        )
        assert np.corrcoef(lavd[ok], reference[ok])[0, 1] > 0.95

    assert errors[4] < errors[2] < errors[1], errors
    assert errors[1] < 0.15, "even first order should track LAVD on a smooth flow"
    assert errors[4] < 0.05


def test_one_bad_particle_must_not_poison_every_other(scene) -> None:
    """The failure this cost a figure to find.

    `<omega>` is a spatial *mean*, so a single particle carrying an absurd
    vorticity at one step moves the centre for every particle at that step.
    The symptom is diagnostic: a LAVD field that is uniformly wrong rather
    than wrong in patches, because the contamination is global.

    Here the contamination is injected directly, to show the mechanism
    without needing a flow that produces it.
    """

    vorticity = np.tile(np.array([1.0, 2.0, 1.5, 2.5]), (200, 1))
    times = np.linspace(0.0, 4.0, 5)
    clean = lavd_from_vorticity(vorticity, times, centre="mean")

    poisoned = vorticity.copy()
    poisoned[0, 2] = 4.7e9                       # one particle, one step
    with pytest.warns(RuntimeWarning, match="single particle"):
        contaminated = lavd_from_vorticity(poisoned, times, centre="mean")

    # Every *other* particle is wrecked, not just particle 0.
    assert np.median(np.abs(contaminated[1:] - clean[1:])) > 1e5

    # Dropping the offending particle -- what the validity mask does --
    # restores everyone else exactly.
    masked = poisoned.copy()
    masked[0, :] = np.nan
    repaired = lavd_from_vorticity(masked, times, centre="mean")
    assert repaired[1:] == pytest.approx(clean[1:])
    assert np.isnan(repaired[0])


def test_the_default_centre_absorbs_a_lone_outlier() -> None:
    """The trimmed default must survive what wrecks the plain mean.

    Particle 0 is still wrong -- nothing can rescue its own value -- but it
    must no longer set the centre for the other 199.
    """

    vorticity = np.tile(np.array([1.0, 2.0, 1.5, 2.5]), (200, 1))
    times = np.linspace(0.0, 4.0, 5)
    clean = lavd_from_vorticity(vorticity, times)

    poisoned = vorticity.copy()
    poisoned[0, 2] = 4.7e9
    trimmed = lavd_from_vorticity(poisoned, times)

    assert trimmed[1:] == pytest.approx(clean[1:], rel=1e-9)


def test_trimming_barely_moves_clean_data(scene) -> None:
    """The default must not quietly change results on well-behaved input.

    If it did, it would be a redefinition of LAVD rather than a more robust
    estimator of the same quantity.
    """

    vorticity = reference_vorticity(
        scene["flow"], scene["positions"], scene["times"]
    )
    plain = lavd_from_vorticity(vorticity, scene["times"], centre="mean")
    trimmed = lavd_from_vorticity(vorticity, scene["times"])

    scale = np.nanmedian(np.abs(plain))
    assert np.nanmax(np.abs(trimmed - plain)) / scale < 0.01


@pytest.fixture(scope="module")
def one_bad_interval(scene):
    """A block of tracers made degenerate at a *single* interval start.

    Collapsing them onto one point leaves their neighbourhoods rank-deficient
    there and nowhere else, which is how a partially usable tracer actually
    arises: a cloud that thins, a drifter that drifts into a gap, an array
    that loses coverage for a while and regains it.
    """

    positions = scene["positions"].copy()
    bad_step = 5
    positions[:12, bad_step, :] = scene["positions"][0, bad_step, :]
    return {"positions": positions, "times": scene["times"],
            "bad_step": bad_step, "n_bad": 12}


def test_per_step_validity_keeps_the_intervals_that_worked(one_bad_interval) -> None:
    """The default must not throw away a tracer's good intervals.

    A local gradient is a statement about one interval. A tracer whose
    neighbourhood is degenerate at interval 5 has said nothing about
    interval 2, and discarding interval 2 on that account is a loss of data
    with no inferential justification -- it is exactly the tracers that come
    and go which sparse Lagrangian sampling is supposed to be able to use.
    """

    composed = compose_deformation(
        one_bad_interval["positions"], one_bad_interval["times"],
        order=2, k_neighbors=8, with_vorticity=True,
    )
    n_bad, bad = one_bad_interval["n_bad"], one_bad_interval["bad_step"]
    damaged = composed.vorticity[:n_bad]

    assert np.all(np.isnan(damaged[:, bad])), "the bad interval must be dropped"
    kept = np.isfinite(damaged).sum()
    assert kept == damaged.size - n_bad, (
        f"expected every interval but one to survive per tracer; kept {kept} "
        f"of {damaged.size}"
    )
    # And what survives is physically plausible rather than blown up.
    assert np.nanmax(np.abs(composed.vorticity)) < 1e4


def test_whole_horizon_validity_reproduces_the_strict_rule(one_bad_interval) -> None:
    """The opt-in strict mode still discards the tracer everywhere."""

    composed = compose_deformation(
        one_bad_interval["positions"], one_bad_interval["times"],
        order=2, k_neighbors=8, with_vorticity=True,
        step_validity="whole_horizon",
    )
    dead = ~composed.valid
    assert dead.sum() >= one_bad_interval["n_bad"]
    assert np.all(np.isnan(composed.vorticity[dead])), (
        "whole_horizon must drop every interval of a tracer that failed once"
    )


def test_composed_F_validity_does_not_depend_on_step_validity(one_bad_interval) -> None:
    """`F` is a product over every interval; no policy makes it less so."""

    kwargs = dict(order=2, k_neighbors=8, with_vorticity=True)
    per_step = compose_deformation(
        one_bad_interval["positions"], one_bad_interval["times"],
        step_validity="per_step", **kwargs)
    strict = compose_deformation(
        one_bad_interval["positions"], one_bad_interval["times"],
        step_validity="whole_horizon", **kwargs)

    assert np.array_equal(per_step.valid, strict.valid)
    ok = per_step.valid
    assert np.allclose(per_step.F[ok], strict.F[ok], equal_nan=True)


def test_pulled_back_gradient_is_stricter_than_the_vorticity(one_bad_interval) -> None:
    """`lavd_gradient`'s chain rule needs every *earlier* interval too.

    `omega_i` is read off interval `i`'s own fit, but `d(omega_i)/dx_0`
    transports it through the Jacobian accumulated up to `t_i`. So a failure
    at interval `i` kills the gradient at every interval from `i` onward
    while costing the vorticity only interval `i` itself. Conflating the two
    would report a pulled-back derivative built on a broken composition.
    """

    composed = compose_deformation(
        one_bad_interval["positions"], one_bad_interval["times"],
        order=2, k_neighbors=8, with_vorticity=True, jet_order=2,
    )
    n_bad, bad = one_bad_interval["n_bad"], one_bad_interval["bad_step"]
    n_steps = composed.vorticity.shape[1]

    finite_gradient = np.all(np.isfinite(composed.vorticity_gradient[:n_bad]), axis=2)
    assert not finite_gradient[:, bad:].any(), (
        "the gradient must not survive the interval that broke the composition"
    )
    assert finite_gradient[:, :bad].all(), (
        "intervals before the failure have an intact accumulated Jacobian"
    )
    # The vorticity itself keeps everything except the bad interval.
    finite_vorticity = np.isfinite(composed.vorticity[:n_bad])
    assert finite_vorticity.sum() == n_bad * (n_steps - 1)
    assert composed.step_valid_prefix[:n_bad, bad:].sum() == 0
    assert composed.step_valid[:n_bad].sum() == n_bad * (n_steps - 1)


def test_step_valid_reduces_to_valid(scene) -> None:
    """`valid` is `step_valid` reduced over the interval axis."""

    composed = compose_deformation(
        scene["positions"], scene["times"], order=2, k_neighbors=8,
        with_vorticity=True,
    )
    assert composed.step_valid is not None
    assert np.array_equal(composed.step_valid.all(axis=1), composed.valid)


def test_unknown_step_validity_is_rejected(scene) -> None:
    with pytest.raises(ValueError, match="step_validity"):
        compose_deformation(scene["positions"], scene["times"], order=1,
                            k_neighbors=8, step_validity="sometimes")


# ---------------------------------------------------------------------------
# Trajectories that do not span the horizon
# ---------------------------------------------------------------------------


def test_tracers_with_gaps_are_used_over_the_intervals_they_span(scene) -> None:
    """Late starts, early stops and holes must not disqualify a whole array.

    A drifter deployed halfway through, or one that stops reporting, still
    observes the deformation over the intervals it does span. Requiring the
    whole horizon would discard exactly the tracers real arrays are made of.
    """

    positions = scene["positions"].copy()
    n_steps = scene["times"].size - 1
    positions[:40, 8:, :] = np.nan       # stops reporting at index 8
    positions[40:70, :3, :] = np.nan     # deployed at index 3
    positions[70:90, 5:7, :] = np.nan    # a two-sample gap

    composed = compose_deformation(
        positions, scene["times"], order=2, k_neighbors=10,
        with_vorticity=True,
    )
    contributed = composed.step_valid.sum(axis=1)

    # An interval needs both of its endpoints, so the counts are exact.
    assert set(np.unique(contributed[:40])) == {8 - 1}
    assert set(np.unique(contributed[40:70])) == {n_steps - 3}
    assert set(np.unique(contributed[70:90])) == {n_steps - 3}
    assert set(np.unique(contributed[90:])) == {n_steps}

    # The composed F is a product over every interval, so only the tracers
    # observed throughout can have one.
    assert composed.valid.sum() == positions.shape[0] - 90
    assert np.all(np.isfinite(composed.vorticity[contributed > 0]).any(axis=1))


def test_gaps_do_not_perturb_the_tracers_that_have_none(scene) -> None:
    """Dropping a tracer from an interval must not move anybody else's fit.

    It does change the neighbour sets, so the fits are not identical -- but a
    handful of absentees out of hundreds must not move the field materially,
    or the estimator would be reporting who was observed rather than the flow.
    """

    positions = scene["positions"].copy()
    positions[:20, 6, :] = np.nan

    intact = compose_deformation(scene["positions"], scene["times"], order=2,
                                 k_neighbors=10, with_vorticity=True)
    gappy = compose_deformation(positions, scene["times"], order=2,
                                k_neighbors=10, with_vorticity=True)

    others = slice(20, None)
    scale = np.nanmedian(np.abs(intact.vorticity[others]))
    delta = np.abs(gappy.vorticity[others] - intact.vorticity[others])
    assert np.nanmedian(delta) / scale < 0.05


def test_complete_data_is_untouched_by_the_gap_handling(scene) -> None:
    """The observed-subset path must be a no-op when nothing is missing."""

    composed = compose_deformation(scene["positions"], scene["times"], order=2,
                                   k_neighbors=10, with_vorticity=True)
    assert composed.valid.all()
    assert composed.step_valid.all()


def test_an_interval_with_too_few_observed_tracers_fails_cleanly(scene) -> None:
    """A starved interval is a failure, not an exception."""

    positions = scene["positions"].copy()
    positions[1:, 4, :] = np.nan          # one tracer left at index 4

    composed = compose_deformation(positions, scene["times"], order=1,
                                   k_neighbors=8, with_vorticity=True)
    starved = composed.step_valid[:, 3:5]
    assert not starved.any(), "no fit is possible on either side of index 4"
    assert not composed.valid.any(), "no composed F can span the starved step"
    # Intervals away from the gap are still usable.
    assert composed.step_valid[:, 0].all()


def test_vorticity_rejects_dimensions_it_has_no_curl_for(scene) -> None:
    """Four dimensions has no vector curl; it must fail rather than guess."""

    positions = np.zeros((10, 4, 4))
    with pytest.raises(ValueError, match="dim 2 or 3"):
        compose_deformation(positions, np.linspace(0.0, 1.0, 4),
                            order=1, k_neighbors=5, with_vorticity=True)


def test_three_dimensional_vorticity_is_a_vector_per_step() -> None:
    """In space the curl has three components, so the per-step vorticity
    gains an axis and the composed jet's derivatives gain one with it."""

    rng = np.random.default_rng(5)
    n, n_times = 60, 4
    start = rng.uniform(-1.0, 1.0, size=(n, 3))
    times = np.linspace(0.0, 0.3, n_times)
    # Solid-body rotation about z at rate omega_z = 2 * spin.
    spin = 0.7
    positions = np.empty((n, n_times, 3))
    for t_index, t in enumerate(times):
        angle = spin * t
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                             [np.sin(angle), np.cos(angle), 0.0],
                             [0.0, 0.0, 1.0]])
        positions[:, t_index, :] = start @ rotation.T
    composed = compose_deformation(positions, times, order=1, k_neighbors=12,
                                   with_vorticity=True)
    assert composed.vorticity.shape == (n, n_times - 1, 3)
    mean = np.nanmean(composed.vorticity, axis=(0, 1))
    np.testing.assert_allclose(mean, [0.0, 0.0, 2.0 * spin], atol=5e-2)


# ---------------------------------------------------------------------------
# Three dimensions: the deviation is a vector and LAVD averages its norm
# ---------------------------------------------------------------------------


def _vector_field(x):
    return np.stack([np.sin(x[..., 0]) + 2.0 * x[..., 1],
                     x[..., 2] ** 2,
                     x[..., 0] * x[..., 1]], axis=-1)


def _vector_field_derivatives(x):
    n = x.shape[0]
    jac = np.zeros((n, 3, 3))
    jac[:, 0, 0] = np.cos(x[:, 0])
    jac[:, 0, 1] = 2.0
    jac[:, 1, 2] = 2.0 * x[:, 2]
    jac[:, 2, 0] = x[:, 1]
    jac[:, 2, 1] = x[:, 0]
    hess = np.zeros((n, 3, 3, 3))
    hess[:, 0, 0, 0] = -np.sin(x[:, 0])
    hess[:, 2, 0, 1] = hess[:, 2, 1, 0] = 1.0
    hess[:, 1, 2, 2] = 2.0
    return jac, hess


@pytest.fixture(scope="module")
def vector_lavd_scene():
    points = np.random.default_rng(3).uniform(-1.0, 1.0, size=(600, 3))
    vorticity = _vector_field(points)[:, None, :]
    jac, hess = _vector_field_derivatives(points)
    return (points, vorticity, jac[:, None, :, :], hess[:, None, :, :, :],
            np.array([0.0, 1.0]))


def test_lavd_in_space_is_the_norm_of_the_vector_deviation(vector_lavd_scene):
    points, vorticity, _, _, times = vector_lavd_scene
    centre = np.nanmean(vorticity, axis=0)[0]
    expected = np.linalg.norm(_vector_field(points) - centre, axis=-1)
    np.testing.assert_allclose(
        lavd_from_vorticity(vorticity, times, centre="mean"), expected)


def test_the_vector_lavd_gradient_matches_finite_differences(vector_lavd_scene):
    from lgr.flows.integration import lavd_gradient

    points, vorticity, jac, _, times = vector_lavd_scene
    centre = np.nanmean(vorticity, axis=0)[0]
    analytic = lavd_gradient(vorticity, jac, times, centre="mean")

    def value(at):
        return np.linalg.norm(_vector_field(at) - centre, axis=-1)

    step = 1e-5
    numeric = np.zeros_like(analytic)
    for k in range(3):
        shift = np.zeros(3)
        shift[k] = step
        numeric[:, k] = (value(points + shift) - value(points - shift)) / (2 * step)
    np.testing.assert_allclose(analytic, numeric, atol=1e-6)


def test_the_vector_lavd_hessian_matches_finite_differences(vector_lavd_scene):
    from lgr.flows.integration import lavd_hessian

    points, vorticity, jac, hess, times = vector_lavd_scene
    centre = np.nanmean(vorticity, axis=0)[0]
    analytic = lavd_hessian(vorticity, hess, times, centre="mean",
                            vorticity_gradient=jac)

    def value(at):
        return np.linalg.norm(_vector_field(at) - centre, axis=-1)

    step = 1e-5
    numeric = np.zeros_like(analytic)
    for k in range(3):
        a = np.zeros(3)
        a[k] = step
        for l in range(3):
            b = np.zeros(3)
            b[l] = step
            numeric[:, k, l] = (
                value(points + a + b) - value(points + a - b)
                - value(points - a + b) + value(points - a - b)
            ) / (4 * step * step)
    np.testing.assert_allclose(analytic, numeric, atol=1e-4)
    np.testing.assert_allclose(analytic, np.swapaxes(analytic, 1, 2))


def test_the_vector_hessian_refuses_to_guess_the_jacobian(vector_lavd_scene):
    """The Hessian of a norm depends on the Jacobian; silently dropping the
    cross term would give a plausible-looking wrong answer."""
    from lgr.flows.integration import lavd_hessian

    _, vorticity, _, hess, times = vector_lavd_scene
    with pytest.raises(ValueError, match="vorticity_gradient"):
        lavd_hessian(vorticity, hess, times)
