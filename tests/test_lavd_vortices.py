"""LAVD gradients from the jet, and vortex membership without a grid.

Two capabilities that the FTLE machinery does not supply. The LAVD gradient
needs the chain rule through the composition rather than the composed jet
directly, and vortex membership is a *maximum* problem rather than a ridge
problem, which changes what a scattered array can answer.
"""

from __future__ import annotations

import numpy as np
import pytest

from lgr.flows.gyre import DoubleGyre
from lgr.flows.integration import (
    compose_deformation,
    integrate_particles,
    lavd_from_vorticity,
    lavd_gradient,
    reference_vorticity,
    vortex_basins,
)


# ---------------------------------------------------------------------------
# Vortex basins -- no derivatives, no interpolation
# ---------------------------------------------------------------------------


def _two_vortices_and_a_ripple(n=2500, seed=3):
    rng = np.random.default_rng(seed)
    points = rng.uniform(0.0, 1.0, size=(n, 2))

    def bump(centre, amplitude, width):
        offset = ((points[:, 0] - centre[0]) ** 2
                  + (points[:, 1] - centre[1]) ** 2)
        return amplitude * np.exp(-offset / (2 * width * width))

    values = (bump((0.30, 0.30), 1.00, 0.09)
              + bump((0.75, 0.70), 0.80, 0.09)
              + bump((0.55, 0.25), 0.04, 0.03))     # too small to be a vortex
    return points, values


def test_basins_find_known_vortices_and_reject_a_ripple() -> None:
    # Explicit prominence, not the default. The ripple is 4% of the field
    # range, so which side of the threshold it lands on is exactly what the
    # parameter controls -- pinning it to whatever the default happens to be
    # would make this a test of the default rather than of the mechanism.
    points, values = _two_vortices_and_a_ripple()
    found = vortex_basins(points, values, prominence=0.15, floor_quantile=0.6)

    assert found["n_basins"] == 2, found["n_basins"]
    cores = points[found["is_core"]]
    for centre in ((0.30, 0.30), (0.75, 0.70)):
        distance = np.min(np.linalg.norm(cores - np.array(centre), axis=1))
        assert distance < 0.05, (centre, distance)


def test_basins_do_not_tile_the_domain() -> None:
    """A vortex is a region of *elevated* rotation, not merely one that drains
    somewhere. Without the floor the basins grow until every tracer is inside
    one and membership stops meaning anything."""

    points, values = _two_vortices_and_a_ripple()
    labelled = vortex_basins(points, values)["label"] >= 0
    assert 0.05 < labelled.mean() < 0.75, labelled.mean()

    flooded = vortex_basins(points, values, floor_quantile=0.0)["label"] >= 0
    assert flooded.mean() > labelled.mean()


def test_prominence_merges_a_shoulder_into_its_peak() -> None:
    """Two overlapping bumps of very unequal height are one vortex with a
    shoulder, not two vortices -- which is the judgement a bare local-maximum
    test cannot make."""

    rng = np.random.default_rng(5)
    points = rng.uniform(0.0, 1.0, size=(3000, 2))

    def bump(centre, amplitude, width):
        offset = ((points[:, 0] - centre[0]) ** 2
                  + (points[:, 1] - centre[1]) ** 2)
        return amplitude * np.exp(-offset / (2 * width * width))

    # Separated enough that the sum genuinely has two maxima -- closer than
    # this and it is unimodal, so there would be nothing for prominence to
    # decide.
    values = bump((0.40, 0.50), 1.0, 0.09) + bump((0.66, 0.50), 0.55, 0.09)
    assert vortex_basins(points, values, prominence=0.02)["n_basins"] == 2
    assert vortex_basins(points, values, prominence=0.30)["n_basins"] == 1


def test_basins_degrade_gracefully_on_a_tiny_array() -> None:
    points = np.random.default_rng(0).uniform(0.0, 1.0, size=(6, 2))
    found = vortex_basins(points, np.arange(6.0))
    assert found["n_basins"] == 0
    assert np.all(found["label"] == -1)


# ---------------------------------------------------------------------------
# The LAVD gradient
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gyre_grid():
    """A regular grid, so the truth field can be differenced with np.gradient
    and both sides share one ensemble for the spatial mean."""

    flow = DoubleGyre()
    horizon = 6.0
    x = np.linspace(0.35, 1.65, 70)
    y = np.linspace(0.12, 0.88, 55)
    mesh_x, mesh_y = np.meshgrid(x, y)
    points = np.column_stack([mesh_x.ravel(), mesh_y.ravel()])
    times = np.linspace(0.0, horizon, 33)
    run = integrate_particles(flow, points, times, with_variational=True,
                              rtol=1e-10, atol=1e-12)
    probe = compose_deformation(run.positions, times, order=1, k_neighbors=8,
                                stride=4, with_vorticity=True)
    exact = reference_vorticity(flow, run.positions, times,
                                step_times=probe.step_times)
    field = lavd_from_vorticity(exact, probe.step_times).reshape(mesh_x.shape)
    d_dy, d_dx = np.gradient(field, y, x)
    truth = np.stack([d_dx.ravel(), d_dy.ravel()], axis=1)
    return run, times, truth


def test_lavd_gradient_matches_the_differenced_field(gyre_grid) -> None:
    """Direction is asserted hardest: it is what a vortex boundary consumes,
    and it is what the chain rule through the composition would get wrong."""

    run, times, truth = gyre_grid
    composed = compose_deformation(run.positions, times, order=4,
                                   k_neighbors=30, stride=4,
                                   with_vorticity=True, jet_order=2)
    assert composed.vorticity_gradient is not None
    gradient = lavd_gradient(composed.vorticity, composed.vorticity_gradient,
                             composed.step_times)

    ok = composed.valid & np.all(np.isfinite(gradient), axis=1)
    assert ok.sum() > 0.9 * ok.size

    cosine = (np.sum(gradient * truth, axis=1)
              / (np.linalg.norm(gradient, axis=1) * np.linalg.norm(truth, axis=1)))
    assert np.nanmedian(cosine[ok]) > 0.97

    scale = np.median(np.linalg.norm(truth, axis=1))
    error = np.linalg.norm(gradient - truth, axis=1)
    assert np.nanmedian(error[ok]) / scale < 0.25


def test_the_vorticity_gradient_needs_asking_for(gyre_grid) -> None:
    """It costs a Hessian per step; nobody pays for that by default."""

    run, times, _ = gyre_grid
    plain = compose_deformation(run.positions, times, order=4, k_neighbors=30,
                                stride=4, with_vorticity=True)
    assert plain.vorticity_gradient is None


def test_lavd_gradient_validates_its_shapes() -> None:
    with pytest.raises(ValueError, match="vorticity_gradient must be"):
        lavd_gradient(np.zeros((4, 3)), np.zeros((4, 3)), np.arange(4.0))
    with pytest.raises(ValueError, match="interval endpoints"):
        lavd_gradient(np.zeros((4, 3)), np.zeros((4, 3, 2)), np.arange(3.0))


# ---------------------------------------------------------------------------
# Haller's criterion: the outermost *convex* level set
# ---------------------------------------------------------------------------


def _round_and_crescent(n=3000, seed=3):
    rng = np.random.default_rng(seed)
    points = rng.uniform(0.0, 1.0, size=(n, 2))

    def bump(centre, amplitude, width):
        offset = ((points[:, 0] - centre[0]) ** 2
                  + (points[:, 1] - centre[1]) ** 2)
        return amplitude * np.exp(-offset / (2 * width * width))

    # A round vortex, and a crescent made by gouging a bump out of a bump.
    crescent = bump((0.75, 0.70), 1.0, 0.10) - 0.85 * bump((0.80, 0.75), 1.0, 0.07)
    return points, bump((0.30, 0.30), 1.0, 0.09) + np.maximum(crescent, 0.0)


def test_a_coherent_vortex_is_smaller_than_its_basin() -> None:
    """The whole point of the convexity test.

    A watershed basin runs out to the saddle; the outermost convex level set
    closes well inside that. If these came out the same size the criterion
    would not be doing anything.
    """

    from lgr.flows.integration import coherent_vortices

    points, values = _round_and_crescent()
    basins = vortex_basins(points, values)
    vortices = coherent_vortices(points, values)

    assert vortices["n_vortices"] >= 1
    assert (vortices["label"] >= 0).sum() < 0.5 * (basins["label"] >= 0).sum()
    inside_basin = basins["label"][vortices["label"] >= 0] >= 0
    assert np.all(inside_basin), "a vortex escaped its own basin"


def test_the_round_feature_survives_and_the_crescent_does_not() -> None:
    """A filament is not a vortex, and returning its basin anyway is the
    error this function exists to fix."""

    from lgr.flows.integration import coherent_vortices

    points, values = _round_and_crescent()
    vortices = coherent_vortices(points, values, prominence=0.15,
                                 floor_quantile=0.6)
    cores = points[vortices["is_core"]]

    to_round = np.min(np.linalg.norm(cores - np.array([0.30, 0.30]), axis=1))
    assert to_round < 0.06, to_round
    # Nothing coherent should be reported at the crescent.
    if len(cores) > 1:
        to_crescent = np.min(
            np.linalg.norm(cores - np.array([0.75, 0.70]), axis=1))
        assert to_crescent > 0.06, to_crescent


def test_every_reported_vortex_meets_the_threshold() -> None:
    from lgr.flows.integration import coherent_vortices

    points, values = _round_and_crescent()
    for threshold in (0.05, 0.15, 0.40):
        found = coherent_vortices(points, values,
                                  convexity_deficiency=threshold)
        achieved = found["deficiency"][np.isfinite(found["deficiency"])]
        assert np.all(achieved <= threshold + 1e-9), (threshold, achieved.max())


def test_a_looser_threshold_admits_more() -> None:
    """Monotonic in the tolerance, which a criterion had better be."""

    from lgr.flows.integration import coherent_vortices

    points, values = _round_and_crescent()
    tight = (coherent_vortices(points, values,
                               convexity_deficiency=0.03)["label"] >= 0).sum()
    loose = (coherent_vortices(points, values,
                               convexity_deficiency=0.50)["label"] >= 0).sum()
    assert loose >= tight


def test_alpha_shape_area_sees_a_hole() -> None:
    """The convex hull cannot, which is why the region area is estimated from
    the points rather than from their hull."""

    from lgr.flows.integration import _alpha_shape_area

    rng = np.random.default_rng(0)
    points = rng.uniform(-1.0, 1.0, size=(4000, 2))
    disc = points[np.linalg.norm(points, axis=1) < 1.0]
    radius = np.linalg.norm(disc, axis=1)
    annulus = disc[radius > 0.5]

    full = _alpha_shape_area(disc, 2.5)
    holed = _alpha_shape_area(annulus, 2.5)
    assert full > 0 and holed > 0
    # The hole is a quarter of the disc's area; the estimate must notice.
    assert holed < 0.85 * full, (holed, full)


# ---------------------------------------------------------------------------
# Convexity pointwise, with no set operations
# ---------------------------------------------------------------------------


def _elliptic_field(a=1.7, b=0.8, n=2000, seed=0):
    """`u = -(x^2/a^2 + y^2/b^2)/2`: level sets are ellipses of known curvature."""

    points = np.random.default_rng(seed).normal(size=(n, 2)) * 0.6
    gradient = np.stack([-points[:, 0] / a ** 2, -points[:, 1] / b ** 2], -1)
    curvature = np.zeros((n, 2, 2))
    curvature[:, 0, 0] = -1.0 / a ** 2
    curvature[:, 1, 1] = -1.0 / b ** 2
    return points, gradient, curvature, a, b


def test_level_set_curvature_is_exact() -> None:
    """Against the analytic curvature of the level ellipse through each point.

    This is the identity the whole approach rests on, so it is checked against
    a closed form rather than against a finite difference.
    """

    from lgr.flows.integration import level_set_convexity

    points, gradient, curvature, a, b = _elliptic_field()
    kappa = level_set_convexity(gradient, curvature)["kappa"]

    squared = points[:, 0] ** 2 / a ** 2 + points[:, 1] ** 2 / b ** 2
    semi_a, semi_b = a * np.sqrt(squared), b * np.sqrt(squared)
    truth = (semi_a ** 4 * semi_b ** 4
             / (semi_b ** 4 * points[:, 0] ** 2
                + semi_a ** 4 * points[:, 1] ** 2) ** 1.5)
    # Points near the origin have no usable tangent and return NaN by design;
    # comparing them against a finite truth would be testing the wrong thing.
    defined = np.isfinite(kappa)
    assert defined.mean() > 0.9
    assert np.allclose(kappa[defined], truth[defined], rtol=1e-9)


def test_a_hill_is_convex_and_a_saddle_is_not() -> None:
    from lgr.flows.integration import level_set_convexity

    _, gradient, curvature, _, _ = _elliptic_field()
    assert np.all(level_set_convexity(gradient, curvature)["convex"])

    points = np.random.default_rng(1).normal(size=(2000, 2))
    saddle_grad = np.stack([-points[:, 0], points[:, 1]], -1)
    saddle_curv = np.zeros((2000, 2, 2))
    saddle_curv[:, 0, 0], saddle_curv[:, 1, 1] = -1.0, 1.0
    convex = level_set_convexity(saddle_grad, saddle_curv)["convex"]
    assert 0.2 < 1.0 - convex.mean() < 0.8, convex.mean()


def test_a_vanishing_gradient_falls_back_to_definiteness() -> None:
    """At a core there is no tangent, and kappa diverges. A negative-definite
    Hessian makes the test direction-independent, which is the right answer."""

    from lgr.flows.integration import level_set_convexity

    gradient = np.zeros((3, 2))
    curvature = np.zeros((3, 2, 2))
    curvature[:, 0, 0], curvature[:, 1, 1] = -2.0, -1.0     # negative definite
    found = level_set_convexity(gradient, curvature)
    assert np.all(found["convex"])
    assert np.all(np.isnan(found["kappa"]))                 # undefined, not faked

    curvature[:, 1, 1] = +1.0                               # indefinite
    assert not np.any(level_set_convexity(gradient, curvature)["convex"])


def test_convexity_needs_at_least_two_dimensions() -> None:
    from lgr.flows.integration import level_set_convexity

    with pytest.raises(ValueError, match="dim >= 2"):
        level_set_convexity(np.zeros((4, 1)), np.zeros((4, 1, 1)))


def _sphere_field(points):
    """u = -|x|^2/2: level sets are spheres, gradient magnitude is the radius."""
    grad = -points
    hess = np.repeat(-np.eye(points.shape[1])[None], len(points), axis=0)
    return grad, hess


def test_a_sphere_has_the_curvature_of_its_radius() -> None:
    """In 3-D the shape operator must reproduce 1/r on a sphere of radius r."""
    from lgr.flows.integration import level_set_convexity

    direction = np.random.default_rng(4).normal(size=(300, 3))
    points = 2.0 * direction / np.linalg.norm(direction, axis=1)[:, None]
    found = level_set_convexity(*_sphere_field(points))
    assert found["convex"].all()
    np.testing.assert_allclose(found["kappa"], 0.5, atol=1e-12)


def test_an_ellipsoidal_hill_is_convex_everywhere_in_three_dimensions() -> None:
    from lgr.flows.integration import level_set_convexity

    points = np.random.default_rng(0).normal(size=(400, 3))
    points = points[np.linalg.norm(points, axis=1) > 0.3]
    inverse = np.array([1.0, 1.0 / 1.4 ** 2, 1.0 / 0.7 ** 2])
    grad = -points * inverse
    hess = np.repeat(-np.diag(inverse)[None], len(points), axis=0)
    assert level_set_convexity(grad, hess)["convex"].all()


def test_the_three_dimensional_test_finds_the_convex_sheet_of_a_saddle() -> None:
    """u = (z^2 - x^2 - y^2)/2 is two-sheeted where u > 0, and each sheet is
    convex; where u < 0 the level set is a one-sheeted hyperboloid and is
    not. The pointwise test must reproduce that boundary exactly."""
    from lgr.flows.integration import level_set_convexity

    points = np.random.default_rng(0).normal(size=(400, 3))
    points = points[np.linalg.norm(points, axis=1) > 0.3]
    operator = np.diag([-1.0, -1.0, 1.0])
    found = level_set_convexity(points @ operator,
                                np.repeat(operator[None], len(points), axis=0))
    two_sheeted = (points[:, 2] ** 2 - points[:, 0] ** 2
                   - points[:, 1] ** 2) > 0
    assert np.array_equal(found["convex"], two_sheeted)


def test_the_planar_result_is_unchanged_by_the_general_branch() -> None:
    """d = 2 keeps its own closed form; kappa is still 1/r on a circle."""
    from lgr.flows.integration import level_set_convexity

    # A fixed radius, so no sample lands in the weak-gradient branch where
    # kappa is undefined by construction.
    angle = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    points = 2.0 * np.column_stack([np.cos(angle), np.sin(angle)])
    found = level_set_convexity(*_sphere_field(points))
    assert found["convex"].all()
    np.testing.assert_allclose(found["kappa"], 0.5, atol=1e-12)


def _two_bumps_with_derivatives(n=4000, seed=3):
    points = np.random.default_rng(seed).uniform(0.0, 1.0, size=(n, 2))

    def value(centre, amplitude, width):
        offset = ((points - np.array(centre)) ** 2).sum(1)
        return amplitude * np.exp(-offset / (2 * width * width))

    def grad(centre, amplitude, width):
        delta = points - np.array(centre)
        return -value(centre, amplitude, width)[:, None] * delta / width ** 2

    def hess(centre, amplitude, width):
        delta = points - np.array(centre)
        return value(centre, amplitude, width)[:, None, None] * (
            np.einsum("ni,nj->nij", delta, delta) / width ** 4
            - np.eye(2)[None] / width ** 2)

    parts = (((0.30, 0.30), 1.00, 0.09), ((0.75, 0.70), 1.00, 0.10),
             ((0.80, 0.75), -0.85, 0.07))
    return (points,
            sum(value(*p) for p in parts),
            sum(grad(*p) for p in parts),
            sum(hess(*p) for p in parts))


def test_convex_vortices_finds_the_cores() -> None:
    from lgr.flows.integration import convex_vortices

    points, values, gradient, curvature = _two_bumps_with_derivatives()
    found = convex_vortices(points, values, gradient, curvature)

    assert found["n_vortices"] >= 1
    cores = points[found["is_core"]]
    to_round = np.min(np.linalg.norm(cores - np.array([0.30, 0.30]), axis=1))
    assert to_round < 0.05, to_round


def test_a_vortex_is_one_piece_around_its_core() -> None:
    """A basin holding a secondary peak must not return that peak's tracers
    as part of the vortex: the boundary is a closed level set around the
    core, so the members form one connected set."""

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from lgr.flows.integration import convex_vortices

    points, values, gradient, curvature = _two_bumps_with_derivatives()
    # prominence=1 merges every peak into a single basin
    found = convex_vortices(points, values, gradient, curvature,
                            prominence=1.0)
    assert found["n_vortices"] == 1
    inside = np.where(found["label"] == 0)[0]
    _, nb = cKDTree(points).query(points, k=11)
    rows = np.repeat(np.arange(points.shape[0]), 10)
    graph = coo_matrix((np.ones(rows.size), (rows, nb[:, 1:].ravel())),
                       shape=(points.shape[0],) * 2).tocsr()
    pieces, _ = connected_components(graph[inside][:, inside], directed=False)
    assert pieces == 1, pieces
    assert found["is_core"][inside].sum() == 1


def test_kappa_r_is_one_for_a_circular_vortex() -> None:
    """The normalisation that makes the tolerance transfer between
    discretisations. A circular level set has `kappa = 1/r` exactly."""

    from lgr.flows.integration import convex_vortices

    points, values, gradient, curvature = _two_bumps_with_derivatives()
    found = convex_vortices(points, values, gradient, curvature)
    inside = found["kappa_hat"][found["label"] >= 0]
    assert np.nanmedian(inside) == pytest.approx(1.0, abs=0.15)


def test_the_tolerance_only_tightens() -> None:
    from lgr.flows.integration import convex_vortices

    points, values, gradient, curvature = _two_bumps_with_derivatives()
    sizes = [(convex_vortices(points, values, gradient, curvature,
                              normalized_tolerance=tol)["label"] >= 0).sum()
             for tol in (0.0, 0.3, 0.6, 0.9)]
    assert sizes == sorted(sizes, reverse=True), sizes
    assert sizes[0] > sizes[-1]


def test_lavd_hessian_validates_its_shapes() -> None:
    from lgr.flows.integration import lavd_hessian

    with pytest.raises(ValueError, match="vorticity_hessian must be"):
        lavd_hessian(np.zeros((4, 3)), np.zeros((4, 3, 2)), np.arange(5.0))
    with pytest.raises(ValueError, match="interval endpoints"):
        lavd_hessian(np.zeros((4, 3)), np.zeros((4, 3, 2, 2)), np.arange(3.0))


def test_the_vorticity_hessian_needs_jet_order_three(gyre_grid) -> None:
    run, times, _ = gyre_grid
    two = compose_deformation(run.positions, times, order=4, k_neighbors=30,
                              stride=4, with_vorticity=True, jet_order=2)
    assert two.vorticity_hessian is None
    three = compose_deformation(run.positions, times, order=4, k_neighbors=30,
                                stride=4, with_vorticity=True, jet_order=3)
    assert three.vorticity_hessian is not None
    assert three.vorticity_hessian.shape[-2:] == (2, 2)


def _dominant_peak_and_a_neighbour(n=120, seed=1):
    """A tall peak with a smaller one beside it, at sparse density.

    The geometry that breaks a tallest-basin-wins saddle rule: the tracers
    between the two peaks touch both basins, and awarding all of them to
    the taller one leaves the smaller peak below ``min_size``. Density is
    the point -- at a few hundred samples each basin has members to spare
    and both rules agree, which is why the defect only shows on scattered
    tracer data.
    """
    rng = np.random.default_rng(seed)
    points = rng.uniform(0.0, 1.0, size=(n, 2))

    def bump(centre, amplitude, width):
        offset = ((points[:, 0] - centre[0]) ** 2
                  + (points[:, 1] - centre[1]) ** 2)
        return amplitude * np.exp(-offset / (2 * width * width))

    values = bump((0.37, 0.50), 1.00, 0.14) + bump((0.63, 0.50), 0.70, 0.09)
    return points, values


def _bump_derivatives(points):
    """Analytic gradient and Hessian of the field ``_dominant_peak...`` builds."""
    gradient = np.zeros((len(points), 2))
    curvature = np.zeros((len(points), 2, 2))
    eye = np.eye(2)
    for centre, amplitude, width in (((0.37, 0.50), 1.00, 0.14),
                                     ((0.63, 0.50), 0.70, 0.09)):
        offset = points - np.asarray(centre)
        weight = amplitude * np.exp(
            -np.sum(offset ** 2, axis=1) / (2 * width * width))
        gradient += -(weight / width ** 2)[:, None] * offset
        curvature += weight[:, None, None] * (
            np.einsum("ni,nj->nij", offset, offset) / width ** 4
            - eye[None] / width ** 2)
    return gradient, curvature


def test_a_secondary_peak_beside_a_dominant_one_keeps_its_basin() -> None:
    points, values = _dominant_peak_and_a_neighbour()
    ascent = vortex_basins(points, values)
    tallest = vortex_basins(points, values, saddle_rule="tallest")

    assert ascent["n_basins"] == 2, ascent["n_basins"]
    cores = points[ascent["is_core"]]
    for centre in ((0.37, 0.50), (0.63, 0.50)):
        distance = np.min(np.linalg.norm(cores - np.array(centre), axis=1))
        assert distance < 0.12, (centre, distance)

    # The old rule hands the tracers between the peaks to the taller basin,
    # starving the smaller one until it falls under min_size and vanishes.
    assert tallest["n_basins"] == 1


def test_the_saddle_rule_does_not_disturb_well_separated_basins() -> None:
    points, values = _two_vortices_and_a_ripple()
    ascent = vortex_basins(points, values, prominence=0.15, floor_quantile=0.6)
    tallest = vortex_basins(points, values, prominence=0.15,
                            floor_quantile=0.6, saddle_rule="tallest")
    assert ascent["n_basins"] == tallest["n_basins"] == 2
    assert np.array_equal(ascent["is_core"], tallest["is_core"])


def test_min_size_reaches_the_segmentation() -> None:
    """``convex_vortices`` must forward its size threshold to the basins.

    The basin pass has a size gate of its own; if the caller's value never
    arrives there, lowering it loosens one of the two gates and the small
    candidates stay deleted.
    """
    from lgr.flows.integration import convex_vortices

    points, values = _dominant_peak_and_a_neighbour()
    gradient, curvature = _bump_derivatives(points)

    small = convex_vortices(points, values, gradient, curvature, min_size=3)
    big = convex_vortices(points, values, gradient, curvature, min_size=60)
    assert small["n_vortices"] >= 2, small["n_vortices"]
    assert big["n_vortices"] < small["n_vortices"]


def _cylinder_field(n=300, radius=2.0, seed=2):
    """u = -(x^2+y^2)/2, independent of z: level sets are cylinders about z.

    The cross-sectional curvature is 1/r and the axial curvature is exactly
    zero, which is the geometry a vortex tube has and the case that decides
    whether the convexity test can see one.
    """
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0.0, 2.0 * np.pi, n)
    points = np.column_stack([radius * np.cos(angle), radius * np.sin(angle),
                              rng.uniform(-3.0, 3.0, n)])
    gradient = np.column_stack([-points[:, 0], -points[:, 1], np.zeros(n)])
    curvature = np.repeat(np.diag([-1.0, -1.0, 0.0])[None], n, axis=0)
    return points, gradient, curvature


def test_the_full_surface_test_rejects_a_tube() -> None:
    """Not a defect to route around silently: a cylinder is a convex set, but
    it is not *strictly* convex, and the whole-surface test asks for strict."""
    from lgr.flows.integration import level_set_convexity

    _, gradient, curvature = _cylinder_field()
    assert level_set_convexity(gradient, curvature)["convex"].sum() == 0


def _plane_about_z(n):
    """The rotation plane of a vortex whose axis is z: the xy-plane."""
    basis = np.zeros((n, 3, 2))
    basis[:, 0, 0] = 1.0
    basis[:, 1, 1] = 1.0
    return basis


def test_the_rotation_plane_recovers_a_tube_exactly() -> None:
    from lgr.flows.integration import level_set_convexity

    points, gradient, curvature = _cylinder_field(radius=2.0)
    found = level_set_convexity(gradient, curvature,
                                rotation_plane=_plane_about_z(len(points)))
    assert found["convex"].all()
    np.testing.assert_allclose(found["kappa"], 0.5, atol=1e-12)


def test_the_planar_case_is_the_same_criterion() -> None:
    """d = 2 with P the whole space must reproduce the published test."""
    from lgr.flows.integration import level_set_convexity

    points = np.random.default_rng(7).normal(size=(300, 2))
    points = points[np.linalg.norm(points, axis=1) > 0.5]
    grad, hess = _sphere_field(points)
    published = level_set_convexity(grad, hess)
    general = level_set_convexity(
        grad, hess,
        rotation_plane=np.repeat(np.eye(2)[None], len(points), axis=0))
    np.testing.assert_allclose(published["kappa"], general["kappa"])
    assert np.array_equal(published["convex"], general["convex"])


def test_the_rotation_plane_comes_from_the_spin_tensor() -> None:
    """In 3-D the plane is the vorticity's orthogonal complement."""
    from lgr.flows.integration import rotation_plane_from_spin

    n = 40
    spin = np.zeros((n, 3, 3))
    spin[:, 1, 0] = 1.0                     # rotation in the xy-plane
    spin[:, 0, 1] = -1.0
    plane = rotation_plane_from_spin(spin)
    # Columns orthonormal, and spanning z^perp.
    gram = np.einsum("nia,nib->nab", plane, plane)
    np.testing.assert_allclose(gram, np.repeat(np.eye(2)[None], n, axis=0),
                               atol=1e-12)
    assert np.allclose(plane[:, 2, :], 0.0, atol=1e-12)


def test_the_spin_plane_is_the_whole_space_in_two_dimensions() -> None:
    from lgr.flows.integration import rotation_plane_from_spin

    spin = np.zeros((5, 2, 2))
    spin[:, 1, 0] = 2.0
    spin[:, 0, 1] = -2.0
    np.testing.assert_allclose(rotation_plane_from_spin(spin),
                               np.repeat(np.eye(2)[None], 5, axis=0))


def test_the_dominant_block_is_chosen_in_four_dimensions() -> None:
    """Two rotation blocks at different rates: the vortex is the faster."""
    from lgr.flows.integration import rotation_plane_from_spin

    spin = np.zeros((3, 4, 4))
    spin[:, 1, 0], spin[:, 0, 1] = 0.3, -0.3     # slow block, x-y
    spin[:, 3, 2], spin[:, 2, 3] = 2.0, -2.0     # fast block, z-w
    plane = rotation_plane_from_spin(spin)
    # The returned plane must be the z-w one: no x or y component.
    assert np.allclose(plane[:, :2, :], 0.0, atol=1e-10)


def test_the_rotation_plane_still_rejects_a_hyperbolic_section() -> None:
    """Restricting to a plane must not make everything convex."""
    from lgr.flows.integration import level_set_convexity

    points, _, _ = _cylinder_field()
    operator = np.diag([-1.0, 1.0, 0.0])
    found = level_set_convexity(points @ operator,
                                np.repeat(operator[None], len(points), axis=0),
                                rotation_plane=_plane_about_z(len(points)))
    assert 0 < found["convex"].sum() < len(points)


def test_a_normal_orthogonal_to_the_plane_uses_the_whole_plane() -> None:
    """The level set is tangent to the rotation plane: T n P is 2-D, not a
    line, and the restriction is the 2x2 problem rather than one scalar."""
    from lgr.flows.integration import level_set_convexity

    n = 50
    gradient = np.tile([0.0, 0.0, 1.0], (n, 1))       # normal along z
    curvature = np.repeat(-np.eye(3)[None], n, axis=0)
    found = level_set_convexity(gradient, curvature,
                                rotation_plane=_plane_about_z(n))
    assert found["convex"].all()
    assert np.isfinite(found["kappa"]).all()


def test_the_rotation_plane_shape_is_checked() -> None:
    from lgr.flows.integration import level_set_convexity

    with pytest.raises(ValueError, match="rotation_plane must be"):
        level_set_convexity(np.ones((4, 3)), np.zeros((4, 3, 3)),
                            rotation_plane=np.ones((4, 3)))


def _tube_with_a_wave_along_its_axis(epsilon=0.02, seed=5):
    """u = -(x^2+y^2)/2 + eps cos z: a tube whose LAVD undulates along its
    axis, as a real one's does. On the axis the gradient is (0, 0, -eps sin z),
    below any sensible floor over the *whole* axis, and the axial curvature
    -eps cos z is positive wherever |z| > pi/2. Every level set is still a
    convex section about the axis; the undulation is not a failure of that.
    """
    rng = np.random.default_rng(seed)
    z_axis = np.linspace(-np.pi, np.pi, 61)
    on_axis = np.column_stack([np.zeros_like(z_axis), np.zeros_like(z_axis),
                               z_axis])
    radius = rng.uniform(0.5, 2.0, 400)
    angle = rng.uniform(0.0, 2.0 * np.pi, 400)
    off_axis = np.column_stack([radius * np.cos(angle), radius * np.sin(angle),
                                rng.uniform(-np.pi, np.pi, 400)])
    points = np.vstack([on_axis, off_axis])
    x, y, z = points.T
    values = -(x ** 2 + y ** 2) / 2.0 + epsilon * np.cos(z)
    gradient = np.column_stack([-x, -y, -epsilon * np.sin(z)])
    curvature = np.zeros((len(points), 3, 3))
    curvature[:, 0, 0] = -1.0
    curvature[:, 1, 1] = -1.0
    curvature[:, 2, 2] = -epsilon * np.cos(z)
    on_axis_mask = np.arange(len(points)) < len(z_axis)
    return points, values, gradient, curvature, on_axis_mask


def test_the_weak_gradient_branch_also_respects_the_rotation_plane() -> None:
    """Along a tube's axis the gradient is weak over the whole axis, not at
    one core point. Asking every direction at once there asks the axis to
    curve -- on the ABC flow that vetoed the strongest tube in the box at its
    second member. With the plane, the axis is never asked."""
    from lgr.flows.integration import level_set_convexity

    points, _, gradient, curvature, on_axis = _tube_with_a_wave_along_its_axis()
    without = level_set_convexity(gradient, curvature)
    with_plane = level_set_convexity(gradient, curvature,
                                     rotation_plane=_plane_about_z(len(points)))
    # The on-axis samples are in the weak regime by construction ...
    assert np.isnan(with_plane["kappa"][on_axis]).all()
    # ... and the undulation makes the whole-space test fail every one of
    # them with positive axial curvature, but never the plane test.
    positive_axial = on_axis & (curvature[:, 2, 2] > 0)
    assert positive_axial.sum() > 10
    assert not without["convex"][positive_axial].any()
    assert with_plane["convex"].all()


def test_an_undulating_tube_is_one_whole_vortex() -> None:
    """End to end: the on-axis samples outrank every off-axis one in u, so a
    single axial failure would set L* above the entire tube body and leave a
    vortex of a few axis samples. The plane keeps the body."""
    from lgr.flows.integration import convex_vortices

    points, values, gradient, curvature, on_axis = \
        _tube_with_a_wave_along_its_axis()
    found = convex_vortices(points, values, gradient, curvature,
                            rotation_plane=_plane_about_z(len(points)))
    assert found["n_vortices"] == 1
    members = found["label"] >= 0
    body = ~on_axis & (np.abs(points[:, 2]) > np.pi / 2)
    # Only the basin floor (the lowest 30% of u) is excluded.
    assert members.mean() > 0.6
    assert members[body].mean() > 0.5
