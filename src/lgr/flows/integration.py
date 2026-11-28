"""Batched trajectory integration and finite-time composition.

Integrating every particle in one ``solve_ivp`` call, optionally carrying the
variational equation ``dPhi/dt = grad v (x, t) Phi`` alongside so the exact
reference deformation is available -- not a finite-difference surrogate.

Also the composition loop that turns short-time local fits into a finite-time
deformation gradient, which is where the estimators in
:mod:`lgr.regression.batched` are actually used at scale.

This module used to live in ``lgr.experiments.flow_kernels``; it is library
code, not figure code.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree

from lgr.regression import jets
from lgr.regression.batched import (
    batched_anchored_gp_deformation,
    batched_optimized_gp_deformation,
    batched_polynomial_deformation,
)
from lgr.regression.weights import WeightSpec


def flow_velocity(flow, points: np.ndarray, t: float) -> np.ndarray:
    """Velocity at ``points`` shaped ``(n, d)``, returned as ``(n, d)``."""

    values = flow.velocity(np.asarray(points, dtype=float).T, float(t))
    return np.asarray(values, dtype=float).T


def flow_gradient(flow, points: np.ndarray, t: float) -> np.ndarray:
    """Velocity gradient at ``points`` shaped ``(n, d)``, returned ``(n, d, d)``.

    Some flows lambdify to a gradient whose constant entries come back as
    scalars rather than arrays, so each entry is broadcast individually
    instead of relying on ``np.asarray`` over the nested list.
    """

    pts = np.asarray(points, dtype=float)
    n, dim = pts.shape
    raw = np.asarray(flow.gradient(pts.T, float(t)), dtype=float)
    if raw.shape == (dim, dim, n):
        return np.moveaxis(raw, 2, 0)
    if raw.shape == (dim, dim):
        # A flow whose gradient is spatially uniform may collapse the batch axis.
        return np.broadcast_to(raw, (n, dim, dim)).copy()
    raise ValueError(
        f"{type(flow).__name__}.gradient returned shape {raw.shape}; expected "
        f"{(dim, dim, n)} for a batch of {n} points. The flow must broadcast "
        "its gradient over points to be usable in the batched benchmarks."
    )


# ---------------------------------------------------------------------------
# Batched integration, optionally with the variational reference
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntegrationResult:
    """Trajectories and, when requested, the exact reference deformation."""

    positions: np.ndarray            # (n_particles, n_times, dim)
    times: np.ndarray                # (n_times,)
    reference_F: np.ndarray | None   # (n_particles, dim, dim) at times[-1]
    #: (n_particles, n_times, dim, dim) -- F(t_0 -> t) at every output time,
    #: populated only when ``keep_reference_history`` is requested. The solver
    #: evaluates the variational state at every output time regardless; this
    #: field merely keeps what would otherwise be discarded, so a stored
    #: trajectory set can be scored at any sub-horizon without re-integrating.
    reference_F_history: np.ndarray | None = None


def integrate_particles(
    flow,
    initial_positions: np.ndarray,
    times: Sequence[float],
    *,
    with_variational: bool = False,
    keep_reference_history: bool = False,
    method: str = "RK45",
    rtol: float = 1.0e-9,
    atol: float = 1.0e-11,
    max_step: float | None = None,
) -> IntegrationResult:
    """Integrate every particle in one batched ``solve_ivp`` call.

    With ``with_variational`` the flow-map Jacobian is carried alongside each
    trajectory by integrating ``dPhi/dt = grad v (x, t) Phi`` from ``Phi = I``.
    That is the exact reference the estimated deformation gradients are scored
    against -- not a finite-difference surrogate.
    """

    x0 = np.asarray(initial_positions, dtype=float)
    if x0.ndim != 2:
        raise ValueError("initial_positions must have shape (n_particles, dim)")
    n, dim = x0.shape
    t_eval = np.asarray(times, dtype=float)

    state0 = x0.ravel()
    if with_variational:
        eye = np.broadcast_to(np.eye(dim), (n, dim, dim)).reshape(n, -1)
        state0 = np.concatenate([state0, eye.ravel()])

    def rhs(t: float, state: np.ndarray) -> np.ndarray:
        pts = state[: n * dim].reshape(n, dim)
        dx = flow_velocity(flow, pts, t)
        if not with_variational:
            return dx.ravel()
        phi = state[n * dim:].reshape(n, dim, dim)
        grad = flow_gradient(flow, pts, t)
        dphi = np.einsum("nij,njk->nik", grad, phi)
        return np.concatenate([dx.ravel(), dphi.ravel()])

    kwargs: dict[str, Any] = {"rtol": float(rtol), "atol": float(atol)}
    if max_step is not None:
        kwargs["max_step"] = float(max_step)
    solution = solve_ivp(
        rhs, (float(t_eval[0]), float(t_eval[-1])), state0,
        method=method, t_eval=t_eval, **kwargs,
    )
    if not solution.success:
        raise RuntimeError(f"trajectory integration failed: {solution.message}")

    positions = solution.y[: n * dim].reshape(n, dim, t_eval.size)
    positions = np.moveaxis(positions, 2, 1)
    reference = None
    history = None
    if with_variational:
        reference = solution.y[n * dim:, -1].reshape(n, dim, dim)
        if keep_reference_history:
            history = solution.y[n * dim:].reshape(n, dim, dim, t_eval.size)
            history = np.moveaxis(history, 3, 1)
    return IntegrationResult(positions=positions, times=t_eval,
                             reference_F=reference,
                             reference_F_history=history)


def add_position_noise(
    positions: np.ndarray,
    sigma: float,
    seed: int | np.random.Generator = 0,
) -> np.ndarray:
    """Add i.i.d. Gaussian position noise to a trajectory array.

    ``sigma`` is an absolute length in domain units, applied independently to
    every observation of every particle -- the observation-noise model of
    outline Experiment F. The reference deformation stays exact (it comes from
    the clean variational integration); only what the estimators see is
    corrupted.
    """

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    pos = np.asarray(positions, dtype=float)
    return pos + rng.normal(scale=float(sigma), size=pos.shape)


@dataclass(frozen=True)
class ComposedResult:
    r"""Composed finite-time deformation for every particle.

    ``integrated_residual`` is the dimensionless trajectory-integrated
    deformation residual of the framework note's section 7,

    .. math::

        \widetilde E_{t_0}^{t_N} = \left(
            \frac{\sum_i \Delta t_i \, \widetilde\rho_i^2}
                 {\sum_i \Delta t_i}
        \right)^{1/2},
        \qquad \widetilde\rho_i = \rho_i / h_i,

    i.e. a step-length-weighted RMS of the initial-radius-normalized
    residual. ``mean_residual`` remains the older, dimensional arithmetic
    mean of the per-step :math:`\rho` for compatibility with callers that
    explicitly need a length. It is not the paper's reported residual.
    """

    F: np.ndarray             # (n_particles, dim, dim)
    #: Validity of the *composed* deformation gradient: true only where every
    #: interval fit succeeded, because ``F`` is a product over all of them.
    #: Per-interval validity is :attr:`step_valid`.
    valid: np.ndarray         # (n_particles,)
    mean_residual: np.ndarray  # (n_particles,) dimensional mean RMS residual per step
    max_condition: np.ndarray  # (n_particles,)
    step_count: int
    integrated_residual: np.ndarray | None = None  # (n_particles,) dimensionless E-tilde(T)
    dof_residual: np.ndarray | None = None         # (n_particles,) dof-corrected E-tilde(T)
    vorticity: np.ndarray | None = None    # (n_particles, n_steps), if requested
    #: ``d(omega_i)/dx0``, ``(n_particles, n_steps, dim)`` --- present only when
    #: ``with_vorticity`` and ``jet_order >= 2`` were both requested. Feeds
    #: :func:`lavd_gradient`.
    vorticity_gradient: np.ndarray | None = None
    #: ``d2(omega_i)/dx0^2``, ``(n_particles, n_steps, dim, dim)`` --- present
    #: only when ``with_vorticity`` and ``jet_order >= 3``. Feeds
    #: :func:`lavd_hessian`.
    vorticity_hessian: np.ndarray | None = None
    #: Per-interval validity, ``(n_particles, n_steps)``. A tracer may be
    #: valid on some intervals and not others; :attr:`valid` is this array
    #: reduced with ``all`` over the interval axis. Use it to count how much
    #: of a partially usable tracer actually contributed.
    step_valid: np.ndarray | None = None
    #: Per-interval validity of the *pulled-back* vorticity derivatives,
    #: ``(n_particles, n_steps)``. Stricter than :attr:`step_valid`: the chain
    #: rule of :func:`lavd_gradient` transports each interval's derivative
    #: through the Jacobian accumulated up to that interval, so it needs every
    #: earlier interval as well.
    step_valid_prefix: np.ndarray | None = None
    step_times: np.ndarray | None = None   # (n_steps + 1,) interval endpoints
    #: Composed jet coefficients in physical units, ``(n_particles, n_terms,
    #: dim)``, when ``jet_order > 1`` was requested. ``None`` otherwise, which
    #: is the default: carrying the jet costs work nobody should pay for
    #: unless they asked. Read the tensors out with :meth:`derivatives`.
    jet: np.ndarray | None = None
    jet_order: int = 1

    def derivatives(self, max_order: int | None = None) -> dict[int, np.ndarray]:
        """Composed derivative tensors ``{1: F, 2: H, 3: T, ...}`` at each tracer.

        Degree 1 is the same ``F`` this class already carries --- first
        derivatives compose using only first derivatives, so the jet cannot
        improve it. The point is degree 2 and above, which without a composed
        jet are not computed at all.
        """

        if self.jet is None:
            raise ValueError(
                "no composed jet: pass jet_order > 1 to compose_deformation"
            )
        dim = self.F.shape[-1]
        return jets.to_derivatives(self.jet, dim, self.jet_order,
                                   max_order=max_order)


#: Index pairs whose antisymmetric part is the curl, per dimension. In the
#: plane the curl is the single out-of-plane scalar; in space it is the
#: familiar three-component vector.
_CURL_PAIRS: dict[int, tuple[tuple[int, int], ...]] = {
    2: ((1, 0),),
    3: ((2, 1), (0, 2), (1, 0)),
}


def _curl(tensor: np.ndarray, dim: int) -> np.ndarray:
    """Curl over a tensor's first two component axes, trailing axes kept.

    ``tensor[:, i, j, ...]`` carries ``d(v_i)/d(x_j)`` followed by however
    many further derivative axes the caller is tracking. The 2-D result drops
    a component axis it would only ever have length one in; the 3-D result
    gains one, which is the whole reason the LAVD machinery downstream has to
    branch on dimension at all.
    """
    parts = [tensor[:, i, j] - tensor[:, j, i] for i, j in _CURL_PAIRS[dim]]
    return parts[0] if dim == 2 else np.stack(parts, axis=1)


def _mask_trailing(values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """NaN out whole rows of ``values`` wherever ``keep`` is False."""
    shape = (-1,) + (1,) * (values.ndim - 1)
    return np.where(keep.reshape(shape), values, np.nan)


def _scatter_step(step: dict, index: np.ndarray, n: int) -> dict:
    """Lift a fit computed on a subset of centres back to the full array.

    Every per-centre entry is written at ``index`` and left invalid elsewhere:
    NaN for floating results, ``False`` for the validity flag, zero for
    integer counts. Scalars, and anything not shaped like a per-centre array,
    pass through untouched.
    """

    out: dict = {}
    for key, value in step.items():
        arr = np.asarray(value)
        if arr.ndim == 0 or arr.shape[0] != index.size:
            out[key] = value
            continue
        if arr.dtype == bool:
            full = np.zeros((n,) + arr.shape[1:], dtype=bool)
        elif np.issubdtype(arr.dtype, np.integer):
            full = np.zeros((n,) + arr.shape[1:], dtype=arr.dtype)
        elif np.issubdtype(arr.dtype, np.floating):
            full = np.full((n,) + arr.shape[1:], np.nan)
        else:
            full = np.empty((n,) + arr.shape[1:], dtype=arr.dtype)
        full[index] = arr
        out[key] = full
    return out


def _empty_step(n: int, dim: int, track_jet: bool, n_jet_terms: int) -> dict:
    """An all-invalid interval, for when too few tracers are observed to fit.

    Carries exactly the keys the composition loop reads, so a starved
    interval flows through it as a failure rather than raising.
    """

    step = {
        "valid": np.zeros(n, dtype=bool),
        "F": np.full((n, dim, dim), np.nan),
        "residual": np.full(n, np.nan),
        "condition": np.full(n, np.nan),
        "length_scale": np.full(n, np.nan),
    }
    if track_jet:
        step["coefficients"] = np.full((n, max(n_jet_terms, 1), dim), np.nan)
        step["hessian"] = np.full((n, dim, dim, dim), np.nan)
        step["third"] = np.full((n, dim, dim, dim, dim), np.nan)
    return step


def compose_deformation(
    positions: np.ndarray,
    times: np.ndarray,
    *,
    order: int = 1,
    model: str = "polynomial",
    k_neighbors: int,
    stride: int = 1,
    ridge: float = 0.0,
    condition_threshold: float = 1.0e12,
    gp_kernel_length_scale: float = 1.0,
    gp_signal_variance: float = 1.0,
    gp_regularization: float = 1.0e-10,
    gp_prior_mean: str = "linear",
    gp_candidates: Sequence[tuple[float, float]] | None = None,
    with_vorticity: bool = False,
    jet_order: int = 1,
    weight_kernel: WeightSpec = None,
    bandwidth: float = 1.0,
    step_validity: str = "per_step",
    periodic: float | Sequence[float] | None = None,
) -> ComposedResult:
    """Compose short-time deformation gradients over strided intervals.

    Neighbours are rebuilt at the start of every interval, which is the
    resampling scheme of the original LGR paper: it keeps each local
    neighbourhood compact as the flow stretches the cloud.

    Trajectories need not span the horizon. A tracer joins an interval when it
    is observed (finite) at both of that interval's endpoints, so late
    deployments, early failures and gaps cost only the intervals they actually
    touch. Mark absences with NaN in ``positions``. The fit runs on the
    observed subset and is scattered back, which keeps every neighbourhood
    handed to the estimators complete -- so this works for the anchored GP
    too, which cannot mask rows of a kernel matrix.

    ``model`` selects the local estimator: ``"polynomial"`` (degree ``order``)
    or ``"gp"`` (anchored RBF with fixed hyperparameters in scaled
    coordinates -- the outline's reproducible GP baseline). The GP defaults to
    a linear LGR prior mean, fitted on the same neighbourhood and weights;
    this leaves the kernel to model the nonlinear residual and keeps the
    composed estimate frame-equivariant under a rotating frame. The optional
    ``"zero"``, ``"identity"`` and ``"quadratic"`` priors are available for
    sensitivity studies; see :func:`batched_anchored_gp_deformation`.

    ``with_vorticity`` additionally records the per-step vorticity implied by
    each interval's Jacobian, :math:`\\nabla v \\approx (F_i - I)/\\Delta t`,
    which is what makes rotation-based diagnostics such as LAVD reachable from
    trajectories alone. It is a first-order approximation in
    :math:`\\Delta t`, exact only in the limit; feed the result to
    :func:`lavd_from_vorticity`. Two dimensions only.

    ``step_validity`` decides how far a failed interval fit propagates, and
    matters only for the per-interval outputs (``vorticity`` and its
    derivatives). The composed ``F`` and ``jet`` are products over every
    interval and are always gated on all of them.

    * ``"per_step"`` (default) --- each interval is judged on its own. A
      tracer whose fit fails at one interval still contributes its vorticity
      at every interval where the fit succeeded. This is what makes tracers
      that are only intermittently well-conditioned --- or that enter and
      leave a usable neighbourhood over the horizon --- worth keeping, and it
      is the behaviour the method's locality argues for: a local gradient is
      a statement about one interval, not about the whole trajectory. The
      pulled-back derivatives ``vorticity_gradient``/``vorticity_hessian``
      are stricter, because their chain rule transports the interval
      derivative through the Jacobian accumulated up to that interval, so
      they additionally require every earlier interval; see
      :attr:`ComposedResult.step_valid_prefix`.
    * ``"whole_horizon"`` --- a tracer that fails at any interval is
      discarded at every interval. Stricter, and occasionally worth it: a
      near-interpolating high-order fit can pass the condition gate and still
      return a wildly inflated derivative, and since
      :func:`lavd_from_vorticity` centres on a spatial mean, one such tracer
      shifts the reference for every other tracer at that step. Failing
      somewhere else is a cheap proxy for that. It costs recall, which is
      why it is no longer the default; `lavd_from_vorticity`'s trimmed
      centre already guards the same failure mode without discarding data.

    ``jet_order`` opts into carrying the whole local jet through the
    composition instead of only its Jacobian. The default of 1 is exactly the
    behaviour above and costs nothing. At ``jet_order = m`` the composed result
    additionally carries derivative tensors up to degree ``m`` --- the terms a
    higher-order fit already paid for in degrees of freedom and conditioning,
    and which every step otherwise throws away.

    This does not improve ``F``. Composing jets and composing Jacobians give
    the same degree-1 answer, because first derivatives compose using only
    first derivatives. What it adds is degree 2 and above; see
    :mod:`lgr.regression.jets`.

    ``periodic`` declares the flow periodic with the given box length (one
    value, or one per axis) and selects neighbours by the minimum-image
    convention. Positions stay unwrapped: the tree is built on the
    coordinates modulo the box, and the image of each neighbour nearest the
    centre at the start of the interval is used at both ends, so the fitted
    displacement is the true one (a periodic flow carries every image along
    the same trajectory, shifted by a constant). Without it, a cloud that
    leaves the box thins in physical space and the neighbourhoods widen
    with time, even though the flow itself repeats.
    """

    if model not in ("polynomial", "gp", "optimized_gp"):
        raise ValueError(f"unknown local model: {model!r}")
    if step_validity not in ("per_step", "whole_horizon"):
        raise ValueError(
            f"unknown step_validity: {step_validity!r}; "
            "expected 'per_step' or 'whole_horizon'"
        )
    jet_order = int(jet_order)
    if jet_order < 1:
        raise ValueError(f"jet_order must be at least 1, got {jet_order}")
    track_jet = jet_order > 1
    if track_jet:
        if jet_order > 3:
            raise ValueError(
                f"jet_order={jet_order}: derivative extraction is implemented "
                "through degree 3"
            )
        if model == "polynomial" and order < jet_order:
            raise ValueError(
                f"jet_order={jet_order} needs a library of at least that "
                f"degree; got order={order}. Unlike the GP, a polynomial "
                "library has no terms above its own degree to differentiate."
            )

    pos = np.asarray(positions, dtype=float)
    n, n_times, dim = pos.shape
    box: np.ndarray | None = None
    if periodic is not None:
        box = np.broadcast_to(np.asarray(periodic, dtype=float), (dim,)).copy()
        if not np.all(np.isfinite(box)) or np.any(box <= 0):
            raise ValueError(f"periodic box lengths must be positive; got {periodic!r}")
    indices = list(range(0, n_times - 1, stride))
    steps = [(i, min(i + stride, n_times - 1)) for i in indices]
    steps = [(i0, i1) for i0, i1 in steps if i1 > i0]

    F = np.broadcast_to(np.eye(dim), (n, dim, dim)).copy()
    alive = np.ones(n, dtype=bool)
    step_valid: list[np.ndarray] = []
    step_valid_prefix: list[np.ndarray] = []
    residual_sum = np.zeros(n)
    residual_count = np.zeros(n)
    max_condition = np.zeros(n)
    # Section-7 accumulators: sum(dt * (rho / h)^2) and sum(dt), so the
    # reported E-tilde(T) is the step-length-weighted *dimensionless* RMS
    # defined by the manuscript. ``residual_sum`` above remains dimensional
    # for the compatibility ``mean_residual`` field.
    weighted_normalized_square_sum = np.zeros(n)
    weighted_normalized_dof_square_sum = np.zeros(n)
    weight_sum = np.zeros(n)
    dof_weight_sum = np.zeros(n)

    if with_vorticity and dim not in _CURL_PAIRS:
        raise ValueError(
            f"with_vorticity supports dim 2 or 3; got {dim}")
    step_vorticity: list[np.ndarray] = []
    step_vorticity_gradient: list[np.ndarray] = []
    step_vorticity_hessian: list[np.ndarray] = []

    jet = jets.identity_jet(n, dim, jet_order) if track_jet else None
    jet_identity = jets.identity_jet(1, dim, jet_order)[0] if track_jet else None
    n_jet_terms = len(jets.jet_terms(dim, jet_order)) if track_jet else 0

    for i0, i1 in steps:
        p0, p1 = pos[:, i0, :], pos[:, i1, :]
        # A tracer contributes to this interval only if it is observed at both
        # ends of it. Trajectories that start late, stop early, or have gaps
        # are then usable over the intervals they do span instead of
        # disqualifying the whole array -- which is the point of an estimator
        # whose statements are local in time. Fitting on the observed subset
        # and scattering back also keeps every neighbourhood handed to the
        # estimators complete, so the anchored GP, which cannot mask rows of a
        # kernel matrix, works here too.
        observed = (np.all(np.isfinite(p0), axis=1)
                    & np.all(np.isfinite(p1), axis=1))
        complete = bool(observed.all())
        centres = np.arange(n) if complete else np.flatnonzero(observed)

        if centres.size < 2:
            step = _empty_step(n, dim, track_jet, n_jet_terms)
        else:
            q0, q1 = (p0, p1) if complete else (p0[centres], p1[centres])
            if box is None:
                tree = cKDTree(q0)
                query = q0
            else:
                query = np.mod(q0, box)
                tree = cKDTree(query, boxsize=box)
            # k + 1 because the query returns the point itself first.
            _, local_idx = tree.query(query, k=min(k_neighbors + 1, centres.size))
            neighbor_idx = np.atleast_2d(np.asarray(local_idx))[:, 1:]

            dx0 = q0[neighbor_idx] - q0[:, None, :]
            dx1 = q1[neighbor_idx] - q1[:, None, :]
            if box is not None:
                # Minimum image at the start of the interval, and the same
                # image at its end: the shift is a constant along the pair.
                shift = box * np.round(dx0 / box)
                dx0 = dx0 - shift
                dx1 = dx1 - shift
            if model == "optimized_gp":
                step = batched_optimized_gp_deformation(
                    dx0, dx1,
                    candidates=gp_candidates,
                    signal_variance=gp_signal_variance,
                    condition_threshold=condition_threshold,
                    prior_mean=gp_prior_mean,
                    jet_order=jet_order,
                    weight_kernel=weight_kernel,
                    bandwidth=bandwidth,
                )
            elif model == "gp":
                step = batched_anchored_gp_deformation(
                    dx0, dx1,
                    kernel_length_scale=gp_kernel_length_scale,
                    signal_variance=gp_signal_variance,
                    ridge=gp_regularization,
                    condition_threshold=condition_threshold,
                    prior_mean=gp_prior_mean,
                    jet_order=jet_order,
                    weight_kernel=weight_kernel,
                    bandwidth=bandwidth,
                )
            else:
                step = batched_polynomial_deformation(
                    dx0, dx1, order=order, ridge=ridge,
                    condition_threshold=condition_threshold,
                    weight_kernel=weight_kernel,
                    bandwidth=bandwidth,
                )
            if not complete:
                step = _scatter_step(step, centres, n)

        ok = step["valid"]
        # `alive` before this interval is folded in: the validity of the
        # composition accumulated *up to* t_i, which is what the chain rule
        # in the vorticity block below transports through.
        prefix_ok = alive.copy()
        alive &= ok
        step_valid.append(ok.copy())
        step_valid_prefix.append(ok & prefix_ok)
        residual_sum[ok] += step["residual"][ok]
        residual_count[ok] += 1.0
        dt_step = float(times[i1] - times[i0])
        weight_sum[ok] += dt_step
        normalized_step = step.get("normalized_residual")
        if normalized_step is None:
            # All built-in fitters provide this key. Keep the fallback for
            # third-party step dictionaries, preserving rho / h exactly.
            with np.errstate(invalid="ignore", divide="ignore"):
                normalized_step = step["residual"] / step["length_scale"]
        normalized_step = np.asarray(normalized_step, dtype=float)
        weighted_normalized_square_sum[ok] += (
            dt_step * normalized_step[ok] ** 2
        )
        dof_step = step.get("dof_residual")
        if dof_step is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                normalized_dof_step = np.asarray(dof_step, dtype=float) / step["length_scale"]
            finite_dof = ok & np.isfinite(normalized_dof_step)
            weighted_normalized_dof_square_sum[finite_dof] += (
                dt_step * normalized_dof_step[finite_dof] ** 2
            )
            dof_weight_sum[finite_dof] += dt_step
        max_condition = np.maximum(max_condition, np.nan_to_num(step["condition"]))

        F_step = np.where(ok[:, None, None], step["F"], np.eye(dim)[None, :, :])
        # Kept before the update: a step's jet is anchored at x(t_i), so the
        # chain rule back to x0 needs the Jacobian accumulated *up to* t_i,
        # not through it.
        F_before = F
        jet_before = jet
        F = np.einsum("nij,njk->nik", F_step, F)

        if track_jet:
            if model == "polynomial":
                # Terms are degree-ascending, so the first `n_jet_terms` of a
                # higher-degree fit are exactly the jet through `jet_order`.
                step_jet = jets.descale(
                    step["coefficients"][:, :n_jet_terms, :],
                    step["length_scale"], dim, jet_order,
                )
            else:
                # A GP has no coefficient vector to slice: its local model is a
                # kernel expansion. The tensors come back already in physical
                # units, so they convert straight to jet coefficients.
                tensors = {1: step["F"]}
                if jet_order >= 2:
                    tensors[2] = step["hessian"]
                if jet_order >= 3:
                    tensors[3] = step["third"]
                step_jet = jets.from_derivatives(tensors, dim, jet_order)
            # A failed step contributes the identity, matching what `F_step`
            # does above: the particle is already marked dead by `alive`, and
            # this only keeps the arithmetic finite until it is masked out.
            step_jet = np.where(ok[:, None, None], step_jet, jet_identity[None])
            jet = jets.compose(step_jet, jet, dim, jet_order)

        if with_vorticity:
            # curl of grad v ~ (F_step - I)/dt, NaN where the fit failed so a
            # bad interval does not quietly contribute zero rotation.
            gradient = (step["F"] - np.eye(dim)[None, :, :]) / dt_step
            omega = _curl(gradient, dim)
            step_vorticity.append(_mask_trailing(omega, ok))
            # `omega` needs only this interval's fit. Its pulled-back
            # derivatives below additionally need `F_before`, hence every
            # earlier interval.
            usable = ok & prefix_ok

            if track_jet:
                # omega is built from F_step, so its spatial derivative is the
                # step's own Hessian; the chain rule back to the initial
                # position then carries it through the accumulated Jacobian:
                #     d(omega)/dx0 = grad_x(omega) . DPhi(t_i).
                # Vorticity is already one derivative of the velocity, so this
                # needs only jet_order 2 -- it starts a rung above sigma.
                step_hessian = jets.to_derivatives(
                    step_jet, dim, jet_order, max_order=2)[2]
                grad_omega = _curl(step_hessian, dim) / dt_step
                chained = (np.einsum("nj,njk->nk", grad_omega, F_before)
                           if dim == 2 else
                           np.einsum("naj,njk->nak", grad_omega, F_before))
                step_vorticity_gradient.append(
                    _mask_trailing(chained, usable))

            if track_jet and jet_order >= 3:
                # Second derivative of omega with respect to x0. The straight
                # sandwich is not enough: the composition itself curves, so a
                # second term carries the step's gradient through the composed
                # *Hessian* up to this interval.
                tensors = jets.to_derivatives(step_jet, dim, jet_order,
                                              max_order=3)
                hess_omega = _curl(tensors[3], dim) / dt_step
                composed_hessian = jets.to_derivatives(
                    jet_before, dim, jet_order, max_order=2)[2]
                if dim == 2:
                    second = (
                        np.einsum("nmp,nmk,npl->nkl", hess_omega,
                                  F_before, F_before)
                        + np.einsum("nm,nmkl->nkl", grad_omega,
                                    composed_hessian)
                    )
                else:
                    second = (
                        np.einsum("namp,nmk,npl->nakl", hess_omega,
                                  F_before, F_before)
                        + np.einsum("nam,nmkl->nakl", grad_omega,
                                    composed_hessian)
                    )
                step_vorticity_hessian.append(_mask_trailing(second, usable))

    # `F` and the composed jet are products over every interval, so they are
    # defined only where all of them succeeded. That is not a policy choice
    # and `step_validity` does not affect it.
    F[~alive] = np.nan
    if jet is not None:
        jet[~alive] = np.nan
    if step_vorticity and step_validity == "whole_horizon":
        # Opt-in: discard a tracer everywhere if it failed anywhere. A
        # near-interpolating high-order fit can pass the condition gate and
        # still return a derivative orders of magnitude too large, and because
        # `lavd_from_vorticity` centres on a spatial mean, one such tracer
        # would shift the reference every *other* tracer is measured against.
        # Failing at some other interval is a cheap proxy for "this tracer
        # sits in a bad neighbourhood", and this trades recall for that
        # protection. The default `per_step` keeps each interval on its own
        # merits and relies on the trimmed centre of `lavd_from_vorticity`
        # for robustness instead.
        for column in step_vorticity:
            column[~alive] = np.nan
        for column in step_vorticity_gradient:
            column[~alive] = np.nan
        for column in step_vorticity_hessian:
            column[~alive] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_residual = np.where(residual_count > 0,
                                 residual_sum / np.maximum(residual_count, 1.0), np.nan)
        positive = weight_sum > 0.0
        integrated = np.where(
            positive,
            np.sqrt(weighted_normalized_square_sum / np.maximum(weight_sum, 1e-300)),
            np.nan,
        )
        integrated_dof = np.where(
            dof_weight_sum > 0.0,
            np.sqrt(
                weighted_normalized_dof_square_sum
                / np.maximum(dof_weight_sum, 1e-300)
            ),
            np.nan,
        )
    return ComposedResult(
        F=F, valid=alive, mean_residual=mean_residual,
        max_condition=max_condition, step_count=len(steps),
        integrated_residual=integrated, dof_residual=integrated_dof,
        # stack, not column_stack: in 3-D each step contributes a
        # vector, so the result is (n, steps, 3) rather than (n, steps).
        vorticity=(np.stack(step_vorticity, axis=1)
                   if step_vorticity else None),
        vorticity_gradient=(np.stack(step_vorticity_gradient, axis=1)
                            if step_vorticity_gradient else None),
        vorticity_hessian=(np.stack(step_vorticity_hessian, axis=1)
                           if step_vorticity_hessian else None),
        step_valid=(np.column_stack(step_valid) if step_valid else None),
        step_valid_prefix=(np.column_stack(step_valid_prefix)
                           if step_valid_prefix else None),
        step_times=(np.asarray([times[i0] for i0, _ in steps] + [times[steps[-1][1]]],
                               dtype=float) if steps else None),
        jet=jet, jet_order=jet_order,
    )


def reference_vorticity(flow, positions: np.ndarray, times: np.ndarray,
                        *, step_times: np.ndarray | None = None) -> np.ndarray:
    """Exact vorticity along trajectories, from the flow's own gradient.

    The estimator side of a LAVD comparison reconstructs `grad v` from
    trajectories; this side evaluates it. Sampling the field directly keeps
    the reference free of the finite-difference-in-time approximation the
    estimator has to make, so a difference between the two is the estimator's.

    ``step_times`` selects the interval starts to evaluate at -- pass
    :attr:`ComposedResult.step_times` to line the reference up with a composed
    fit that used a stride.
    """

    times = np.asarray(times, dtype=float)
    # Interval *starts*, so the result has one column per step and lines up
    # with what `lavd_from_vorticity` expects from the endpoints.
    wanted = (times if step_times is None else np.asarray(step_times, dtype=float))[:-1]
    out = np.empty((positions.shape[0], wanted.size), dtype=float)
    for column, t in enumerate(wanted):
        index = int(np.argmin(np.abs(times - t)))
        gradient = flow_gradient(flow, positions[:, index, :], float(t))
        out[:, column] = gradient[:, 1, 0] - gradient[:, 0, 1]
    return out


def lavd_from_vorticity(vorticity: np.ndarray, times: np.ndarray, *,
                        centre: str = "trimmed", trim: float = 0.02,
                        min_coverage: float = 0.0,
                        time_average: bool = False) -> np.ndarray:
    """LAVD: the trajectory integral of `|omega - <omega>|` over the horizon.

    This is the definition of Haller et al. (2016), ``sum_i dt_i |omega_i -
    <omega>_i|`` over the usable intervals, with no time normalisation.
    ``time_average=True`` divides by the covered time instead and returns the
    mean deviation over the window -- the same field up to the constant
    ``1/T`` for a fully observed tracer, which changes no level set, no
    convexity decision and no basin, but a different quantity for a tracer
    observed over part of the window (see ``min_coverage`` below).

    `<omega>` is the instantaneous spatial mean, taken over the particles that
    are valid at that step -- the usual practical stand-in for the domain
    average, which sparse trajectories cannot supply. Particles with no valid
    step return NaN rather than zero, so an estimator that failed everywhere
    reads as missing rather than as irrotational.

    Because `<omega>` is a *mean*, it is by construction sensitive to
    contamination: a single particle carrying a wildly wrong vorticity at one
    step shifts the centre for every particle at that step, so the damage is
    global rather than local. One local fit that passes its condition gate but
    is physically absurd is enough to wreck the whole field.

    ``centre`` therefore defaults to a 2% trimmed mean. That is *not* a change
    of definition -- `<omega>` is still the spatial mean, and the trimmed mean
    is simply a better estimator of it from a sample that contains outliers.
    Measured on the double gyre, the two agree to 0.19% in the median and
    0.35% at worst as a fraction of the field scale. Pass ``centre="mean"``
    for the untrimmed arithmetic mean. Trimming is skipped below 10 particles,
    where it would discard nothing useful.

    The first line of defence is still upstream: :func:`compose_deformation`
    masks the vorticity of any interval whose fit failed, before the values
    ever get here. What it no longer does by default is mask a tracer's
    *other* intervals as well; pass ``step_validity="whole_horizon"`` there if
    you want that, or ``min_coverage`` here to screen on how much of the
    horizon actually survived.

    ``min_coverage`` screens partially observed tracers. Since
    :func:`compose_deformation` now keeps every interval a tracer actually
    fitted (its ``step_validity="per_step"`` default), a tracer may arrive
    here with only a few usable intervals. The integral then runs over a
    shorter window and is systematically smaller than a fully observed
    tracer's; ``time_average=True`` normalises by the covered time and makes
    the two comparable in magnitude, at the price of reporting a noisier
    estimate of a slightly different thing. Set ``min_coverage`` to the
    fraction of the horizon a tracer must cover to be reported at all; the
    default of ``0.0`` reports every tracer with at least one usable
    interval, and a value near ``1.0`` recovers the old all-or-nothing
    behaviour at this end of the pipeline.
    """

    if centre not in ("trimmed", "mean"):
        raise ValueError(f"unknown centre: {centre!r}")
    if not 0.0 <= float(min_coverage) <= 1.0:
        raise ValueError(
            f"min_coverage must lie in [0, 1]; got {min_coverage!r}")

    vorticity = np.asarray(vorticity, dtype=float)
    endpoints = np.asarray(times, dtype=float)
    if vorticity.ndim not in (2, 3):
        raise ValueError(
            f"vorticity must be (n, steps) in the plane or (n, steps, 3) in "
            f"space; got shape {vorticity.shape}")
    vector = vorticity.ndim == 3
    if endpoints.size != vorticity.shape[1] + 1:
        raise ValueError(
            f"expected {vorticity.shape[1] + 1} interval endpoints for "
            f"{vorticity.shape[1]} steps, got {endpoints.size}"
        )
    dt = np.abs(np.diff(endpoints))[None, :]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns
        if centre == "trimmed" and vorticity.shape[0] >= 10:
            low, high = np.nanpercentile(
                vorticity, [100.0 * trim, 100.0 * (1.0 - trim)], axis=0
            )
            inside = ((vorticity >= low[None, :]) & (vorticity <= high[None, :]))
            spatial_mean = np.nanmean(
                np.where(inside, vorticity, np.nan), axis=0
            )[None, :]
        else:
            spatial_mean = np.nanmean(vorticity, axis=0)[None, :]

        # Early warning for the failure above: if one particle supplies most
        # of a step's mean, the centre is that particle rather than the flow,
        # and every LAVD at that step is wrong. Silent global corruption is
        # far more expensive to find later than a warning is to read now.
        # Only meaningful with enough particles -- in a handful, one holding
        # half the total is arithmetic rather than contamination.
        magnitude = np.linalg.norm(vorticity, axis=2) if vector \
            else np.abs(vorticity)
        dominated = np.zeros(vorticity.shape[1], dtype=bool)
        if vorticity.shape[0] >= 10:
            total = np.nansum(magnitude, axis=0)
            largest = np.nanmax(np.where(np.isfinite(magnitude), magnitude, 0.0),
                                axis=0)
            dominated = total > 0.0
            dominated[dominated] = largest[dominated] > 0.5 * total[dominated]
    if np.any(dominated):
        steps = f"{int(np.count_nonzero(dominated))} of {vorticity.shape[1]} steps"
        consequence = (
            "the trimmed centre absorbs it, but that particle's own LAVD is "
            "still wrong and should be screened out"
            if centre == "trimmed" else
            "<omega> is set by that outlier, so every LAVD at those steps is "
            "wrong -- not just the offending particle's"
        )
        warnings.warn(
            f"a single particle supplies over half the summed vorticity at "
            f"{steps}; {consequence}. See compose_deformation's validity mask.",
            RuntimeWarning, stacklevel=2,
        )
    # In space the deviation is a vector and LAVD averages its Euclidean
    # norm; in the plane the norm of a scalar is its absolute value, which is
    # the classical expression. Either way what follows is a scalar per step.
    residual = vorticity - spatial_mean
    deviation = np.linalg.norm(residual, axis=2) if vector \
        else np.abs(residual)

    finite = np.isfinite(deviation)
    weight = np.where(finite, dt, 0.0)
    total = weight.sum(axis=1)
    # Coverage is measured in step *length*, not step count: an interval is
    # worth what it contributes to the time average, and a strided
    # composition need not have uniform steps.
    covered = total / max(float(np.sum(dt)), 1e-300)
    enough = total > 0.0
    if min_coverage > 0.0:
        enough &= covered >= float(min_coverage)
    with np.errstate(invalid="ignore", divide="ignore"):
        integral = np.nansum(np.where(finite, deviation, 0.0) * weight, axis=1)
        if time_average:
            integral = integral / np.maximum(total, 1e-300)
        lavd = np.where(enough, integral, np.nan)
    return lavd


def ftle_from_F(F: np.ndarray, horizon: float) -> np.ndarray:
    """FTLE = ln(lambda_max(F^T F)) / (2 |T|), NaN where undefined."""

    arr = np.asarray(F, dtype=float)
    finite = np.all(np.isfinite(arr.reshape(arr.shape[0], -1)), axis=1)
    out = np.full(arr.shape[0], np.nan)
    if not np.any(finite):
        return out
    C = np.einsum("nki,nkj->nij", arr[finite], arr[finite])
    lam = np.linalg.eigvalsh(C)[:, -1]
    positive = lam > 0
    values = np.full(lam.shape, np.nan)
    values[positive] = np.log(lam[positive]) / (2.0 * abs(float(horizon)))
    out[finite] = values
    return out


def lavd_gradient(vorticity: np.ndarray, vorticity_gradient: np.ndarray,
                  times: np.ndarray, *, centre: str = "trimmed",
                  trim: float = 0.02, min_coverage: float = 0.0,
                  time_average: bool = False) -> np.ndarray:
    """Spatial gradient of the LAVD field, from the composed jet.

    LAVD is the time integral of `|omega - <omega>|` along the trajectory, so

    .. math::

        \\nabla_{x_0}\\mathrm{LAVD}
        = \\sum_i \\Delta t_i\\,
                 \\mathrm{sgn}(\\omega_i - \\langle\\omega\\rangle_i)\\,
                 \\partial\\omega_i/\\partial x_0

    with the per-step term supplied by :attr:`ComposedResult.vorticity_gradient`
    --- the step's own Hessian chained through the accumulated Jacobian.
    ``time_average`` must match the call to :func:`lavd_from_vorticity` whose
    field this is the gradient of; with ``True`` the sum is divided by the
    covered time.

    Centring matches :func:`lavd_from_vorticity` exactly, including the trimmed
    default, so the gradient is the gradient *of that* field and not of a
    slightly different one. ``<omega>`` is treated as constant in ``x0``: it is
    a mean over every particle, so one particle's own contribution to it is
    ``O(1/N)`` and differentiating through it would be modelling the sample
    rather than the flow.

    The absolute value is not differentiable at ``omega = <omega>``; the sign
    there is taken as zero, which is the subgradient of least magnitude. Steps
    that sit exactly on the centre are measure-zero in practice and contribute
    nothing either way.

    ``min_coverage`` behaves as in :func:`lavd_from_vorticity`, and matters
    more here: the per-step term is the interval derivative pulled back
    through the Jacobian accumulated up to that interval, so a tracer that
    broke the composition early contributes nothing after the break and can
    arrive with very little coverage.

    Returns ``(n_particles, dim)``, NaN where no step was usable.
    """

    if centre not in ("trimmed", "mean"):
        raise ValueError(f"unknown centre: {centre!r}")
    if not 0.0 <= float(min_coverage) <= 1.0:
        raise ValueError(
            f"min_coverage must lie in [0, 1]; got {min_coverage!r}")

    omega = np.asarray(vorticity, dtype=float)
    domega = np.asarray(vorticity_gradient, dtype=float)
    endpoints = np.asarray(times, dtype=float)
    vector = omega.ndim == 3
    expected = omega.ndim + 1
    if domega.ndim != expected or domega.shape[:omega.ndim] != omega.shape:
        raise ValueError(
            f"vorticity_gradient must be {omega.shape + ('dim',)}; "
            f"got {domega.shape}"
        )
    if endpoints.size != omega.shape[1] + 1:
        raise ValueError(
            f"expected {omega.shape[1] + 1} interval endpoints for "
            f"{omega.shape[1]} steps, got {endpoints.size}"
        )
    dt = np.abs(np.diff(endpoints))[None, :]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if centre == "trimmed" and omega.shape[0] >= 10:
            low, high = np.nanpercentile(
                omega, [100.0 * trim, 100.0 * (1.0 - trim)], axis=0
            )
            inside = (omega >= low[None, :]) & (omega <= high[None, :])
            spatial_mean = np.nanmean(np.where(inside, omega, np.nan),
                                      axis=0)[None, :]
        else:
            spatial_mean = np.nanmean(omega, axis=0)[None, :]

        residual = omega - spatial_mean
        if vector:
            # d||d||/dx0 = (d . dd/dx0)/||d||: the unit deviation contracted
            # with the pulled-back vorticity Jacobian. In the plane the unit
            # deviation is just the sign, which is the branch below.
            magnitude = np.linalg.norm(residual, axis=2)
            with np.errstate(invalid="ignore", divide="ignore"):
                unit = residual / magnitude[:, :, None]
            per_step = np.einsum("nsa,nsak->nsk", np.nan_to_num(unit),
                                 np.nan_to_num(domega))
            usable = (np.isfinite(magnitude) & (magnitude > 0.0)
                      & np.all(np.isfinite(domega), axis=(2, 3)))
        else:
            per_step = np.nan_to_num(domega) * np.nan_to_num(
                np.sign(residual))[:, :, None]
            usable = np.isfinite(residual) & np.all(np.isfinite(domega), axis=2)
        weight = np.where(usable, dt, 0.0)
        total = np.sum(weight, axis=1)
        contribution = np.where(usable[:, :, None],
                                weight[:, :, None] * per_step, 0.0)
        out = np.sum(contribution, axis=1)
        if time_average:
            out = out / np.maximum(total, 1e-300)[:, None]
        enough = total > 0.0
        if min_coverage > 0.0:
            enough &= total / max(float(np.sum(dt)), 1e-300) >= float(min_coverage)
    return np.where(enough[:, None], out, np.nan)


def lavd_hessian(vorticity: np.ndarray, vorticity_hessian: np.ndarray,
                 times: np.ndarray, *, centre: str = "trimmed",
                 trim: float = 0.02, min_coverage: float = 0.0,
                 vorticity_gradient: np.ndarray | None = None,
                 time_average: bool = False) -> np.ndarray:
    """Spatial Hessian of the LAVD field, from the composed jet.

    The same time integral as :func:`lavd_gradient` with the per-step term
    differentiated once more, so it consumes
    :attr:`ComposedResult.vorticity_hessian` and needs ``jet_order >= 3``.
    ``time_average`` must match the call to :func:`lavd_from_vorticity`.

    In the plane the per-step term is ``sgn(omega - <omega>) d^2 omega``, and
    the sign is constant almost everywhere, so the second derivative of the
    absolute value is the absolute value of nothing extra. In space the
    deviation is a vector and the norm curves:

    .. math::

        \\partial^2\\|\\bm{d}\\|
        = \\frac{\\bm{J}_{\\cdot k}\\!\\cdot\\!\\bm{J}_{\\cdot l}
                 + \\bm{d}\\!\\cdot\\!\\bm{H}_{\\cdot kl}}{\\|\\bm{d}\\|}
          - \\frac{(\\bm{J}^{\\top}\\bm{d})_k (\\bm{J}^{\\top}\\bm{d})_l}
                  {\\|\\bm{d}\\|^{3}}

    so the Jacobian is needed as well as the Hessian. Pass it as
    ``vorticity_gradient``; it is required when the vorticity is vector
    valued and ignored in the plane.

    ``min_coverage`` behaves as in :func:`lavd_from_vorticity`.

    Returns ``(n_particles, dim, dim)``, symmetric, NaN where no step was
    usable.
    """

    if not 0.0 <= float(min_coverage) <= 1.0:
        raise ValueError(
            f"min_coverage must lie in [0, 1]; got {min_coverage!r}")

    omega = np.asarray(vorticity, dtype=float)
    d2omega = np.asarray(vorticity_hessian, dtype=float)
    endpoints = np.asarray(times, dtype=float)
    vector = omega.ndim == 3
    if d2omega.ndim != omega.ndim + 2 or d2omega.shape[:omega.ndim] != omega.shape:
        raise ValueError(
            f"vorticity_hessian must be {omega.shape + ('dim', 'dim')}; "
            f"got {d2omega.shape}"
        )
    if vector and vorticity_gradient is None:
        raise ValueError(
            "vector-valued vorticity needs vorticity_gradient as well: the "
            "Hessian of a norm depends on the Jacobian, not only on the "
            "second derivative")
    if endpoints.size != omega.shape[1] + 1:
        raise ValueError(
            f"expected {omega.shape[1] + 1} interval endpoints for "
            f"{omega.shape[1]} steps, got {endpoints.size}"
        )
    dt = np.abs(np.diff(endpoints))[None, :]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if centre == "trimmed" and omega.shape[0] >= 10:
            low, high = np.nanpercentile(
                omega, [100.0 * trim, 100.0 * (1.0 - trim)], axis=0)
            inside = (omega >= low[None, :]) & (omega <= high[None, :])
            spatial_mean = np.nanmean(np.where(inside, omega, np.nan),
                                      axis=0)[None, :]
        else:
            spatial_mean = np.nanmean(omega, axis=0)[None, :]

        residual = omega - spatial_mean
        flat = d2omega.reshape(d2omega.shape[:2] + (-1,))
        if vector:
            jac = np.asarray(vorticity_gradient, dtype=float)
            magnitude = np.linalg.norm(residual, axis=2)
            with np.errstate(invalid="ignore", divide="ignore"):
                unit = residual / magnitude[:, :, None]
            unit = np.nan_to_num(unit)
            jac = np.nan_to_num(jac)
            projected = np.einsum("nsa,nsak->nsk", unit, jac)
            with np.errstate(invalid="ignore", divide="ignore"):
                curvature_term = (
                    np.einsum("nsak,nsal->nskl", jac, jac)
                    - np.einsum("nsk,nsl->nskl", projected, projected)
                ) / magnitude[:, :, None, None]
            per_step = curvature_term + np.einsum(
                "nsa,nsakl->nskl", unit, np.nan_to_num(d2omega))
            usable = (np.isfinite(magnitude) & (magnitude > 0.0)
                      & np.all(np.isfinite(flat), axis=2)
                      & np.all(np.isfinite(
                          np.asarray(vorticity_gradient, dtype=float)
                      ), axis=(2, 3)))
        else:
            per_step = np.nan_to_num(d2omega) * np.nan_to_num(
                np.sign(residual))[:, :, None, None]
            usable = np.isfinite(residual) & np.all(np.isfinite(flat), axis=2)
        weight = np.where(usable, dt, 0.0)
        total = np.sum(weight, axis=1)
        contribution = np.where(
            usable[:, :, None, None],
            weight[:, :, None, None] * np.nan_to_num(per_step), 0.0)
        out = np.sum(contribution, axis=1)
        if time_average:
            out = out / np.maximum(total, 1e-300)[:, None, None]
        enough = total > 0.0
        if min_coverage > 0.0:
            enough &= total / max(float(np.sum(dt)), 1e-300) >= float(min_coverage)
    out = 0.5 * (out + np.swapaxes(out, 1, 2))       # symmetric by construction
    return np.where(enough[:, None, None], out, np.nan)


def rotation_plane_from_vorticity(vorticity: np.ndarray) -> np.ndarray:
    """Rotation plane from the vorticity, which is what a composition returns.

    ``vorticity`` is ``(n,)`` in the plane, where the rotation plane is the
    whole space, or ``(n, 3)`` in space, where it is the vorticity's
    orthogonal complement. Feed it the *time mean* over the window: the plane
    wanted is the one the vortex turns in over the horizon, not at an instant.
    For higher dimensions build the spin tensor and use
    :func:`rotation_plane_from_spin`.
    """

    omega = np.asarray(vorticity, dtype=float)
    if omega.ndim == 1:
        return np.repeat(np.eye(2)[None], omega.shape[0], axis=0)
    if omega.ndim == 2 and omega.shape[1] == 3:
        return _plane_orthogonal_to(omega)
    raise ValueError(
        f"vorticity must be (n,) in 2-D or (n, 3) in 3-D; got {omega.shape}")


def rotation_plane_from_spin(spin: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the dominant rotation plane of a spin tensor.

    A skew tensor ``W`` decomposes into ``floor(d/2)`` independent rotation
    blocks, each acting in its own 2-plane at its own rate. The vortex lives
    in the fastest of them. Returns ``(n, d, 2)`` with orthonormal columns
    spanning that plane.

    ``d = 2`` has one block and the plane is the whole space. ``d = 3`` has
    one block and one null direction, the vorticity, so the plane is its
    orthogonal complement. Beyond that the blocks are found from the real
    Schur form, which is the general statement the first two are instances
    of.
    """

    W = np.asarray(spin, dtype=float)
    if W.ndim != 3 or W.shape[1] != W.shape[2]:
        raise ValueError(f"spin must be (n, d, d); got {W.shape}")
    n, dim = W.shape[0], W.shape[1]
    if dim == 2:
        return np.repeat(np.eye(2)[None], n, axis=0)
    if dim == 3:
        # Axial vector of W, whose orthogonal complement is the plane.
        axis = np.stack([W[:, 2, 1] - W[:, 1, 2],
                         W[:, 0, 2] - W[:, 2, 0],
                         W[:, 1, 0] - W[:, 0, 1]], axis=1)
        return _plane_orthogonal_to(axis)
    from scipy.linalg import schur                       # noqa: PLC0415

    out = np.zeros((n, dim, 2))
    for i in range(n):
        if not np.all(np.isfinite(W[i])):
            out[i] = np.nan
            continue
        T, Z = schur(W[i], output="real")
        best, rate = 0, -np.inf
        for j in range(dim - 1):
            block = abs(T[j, j + 1])
            if block > rate:
                best, rate = j, block
        out[i] = Z[:, best:best + 2]
    return out


def _plane_orthogonal_to(axis: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the plane perpendicular to each 3-vector."""

    a = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(a, axis=1)
    unit = a / np.maximum(norm, 1e-300)[:, None]
    # Seed with whichever axis is least aligned, so the cross product is
    # well conditioned everywhere.
    seed = np.zeros_like(unit)
    seed[np.arange(len(unit)), np.argmin(np.abs(unit), axis=1)] = 1.0
    first = np.cross(unit, seed)
    first = first / np.maximum(np.linalg.norm(first, axis=1), 1e-300)[:, None]
    second = np.cross(unit, first)
    plane = np.stack([first, second], axis=2)
    plane[norm <= 0.0] = np.nan
    return plane


def _plane_restricted_leading(grad: np.ndarray, S: np.ndarray,
                              plane: np.ndarray) -> np.ndarray:
    """``lambda_max`` of ``S`` on ``T ∩ P``: tangent space meets rotation plane.

    Generically ``T ∩ P`` is a line -- the level set crosses the rotation
    plane transversally -- and the test is the one scalar the planar case has
    always used. Where the normal is itself orthogonal to ``P`` the whole
    plane is tangent and the restriction is the 2x2 problem instead. Both are
    ``lambda_max`` over ``T ∩ P``; only the dimension of that space differs.
    """

    unit = grad / np.maximum(np.linalg.norm(grad, axis=1), 1e-300)[:, None]
    # Components of the normal in the plane basis.
    inplane = np.einsum("ni,nij->nj", unit, plane)
    weight = np.linalg.norm(inplane, axis=1)
    transversal = weight > 1.0e-8

    leading = np.full(len(grad), np.nan)
    if np.any(transversal):
        c = inplane[transversal] / weight[transversal, None]
        # The direction in P orthogonal to the normal's in-plane part.
        perp = np.stack([-c[:, 1], c[:, 0]], axis=1)
        tangent = np.einsum("nij,nj->ni", plane[transversal], perp)
        leading[transversal] = np.einsum(
            "ni,nij,nj->n", tangent, S[transversal], tangent)
    if not np.all(transversal):
        flat = ~transversal
        block = np.einsum("nia,nij,njb->nab", plane[flat], S[flat], plane[flat])
        leading[flat] = np.linalg.eigvalsh(block)[:, -1]
    return leading


def _restricted_leading_eigenvalue(grad: np.ndarray,
                                   S: np.ndarray) -> np.ndarray:
    """``lambda_max`` of ``S`` restricted to the tangent plane of a level set.

    ``P S P`` annihilates the normal, so its spectrum is ``{0}`` together with
    the tangential one, and its largest eigenvalue is not the tangential
    maximum whenever the surface is convex. Pushing the normal direction's
    eigenvalue below every tangential one --- by adding ``c n n'`` with ``c``
    under ``-||S||`` --- recovers the restricted maximum from a plain
    eigenvalue solve, with no tangent basis constructed.
    """
    dim = grad.shape[1]
    unit = grad / np.maximum(np.linalg.norm(grad, axis=1), 1e-300)[:, None]
    projector = np.eye(dim)[None] - np.einsum("ni,nj->nij", unit, unit)
    restricted = np.einsum("nij,njk,nkl->nil", projector, S, projector)
    push = -(1.0 + 2.0 * np.linalg.norm(S, axis=(1, 2)))
    restricted = restricted + push[:, None, None] * np.einsum(
        "ni,nj->nij", unit, unit)
    return np.linalg.eigvalsh(restricted)[:, -1]


def level_set_convexity(gradient: np.ndarray, curvature: np.ndarray, *,
                        gradient_floor: float = 0.05,
                        rotation_plane: np.ndarray | None = None
                        ) -> dict[str, np.ndarray]:
    """Is the level set through each point locally convex? Pointwise.

    For a scalar field ``u`` with `n = grad u/|grad u|` and `t` the unit
    tangent to the level set, the level curve's signed curvature is
    ``kappa = -div(n)``, and expanding the divergence with
    ``tr S = n'Sn + t'St`` collapses it to

    .. math::

        \\kappa = -\\,\\frac{t^\\top S\\,t}{|\\nabla u|}

    Since ``|grad u| > 0``, convexity is the sign of one scalar: ``t'St < 0``.
    No level set is ever extracted --- the geometry of the curve through a
    point is fixed by the field's own first and second derivatives there.

    Where ``|grad u|`` falls below ``gradient_floor`` times its median, the
    tangent is not determined and ``kappa`` diverges. The test still works:
    a negative-definite ``S`` gives ``t'St < 0`` for *every* ``t``, so the
    condition becomes ``lambda_max(S) < 0``, which is the same statement asked
    of all directions at once. This is exactly the situation at a vortex core.
    With a ``rotation_plane`` the same statement is asked of the directions
    in that plane only, ``lambda_max(P'SP) < 0``: along a tube's axis the
    gradient is weak over the whole length of the axis, and the axis is no
    more asked to curve there than anywhere else.

    In ``d >= 3`` the level set is a surface and one tangent no longer fixes
    the geometry: convexity is definiteness of the shape operator
    ``S_shape = -(P S P)/|grad u|`` on the whole tangent plane
    ``T = span(n)^perp``, with ``P = I - n n'``. The test becomes
    ``lambda_max(S|_T) <= 0``, and ``kappa`` is reported as the *smallest*
    principal curvature --- the one that governs convexity, and the only one
    there is when ``d = 2``.

    ``rotation_plane`` switches the three-dimensional test to the
    **cross-section** in a given plane, and is how a *tube* is handled. A vortex
    tube's level surface is strongly curved around the tube and flat along
    it, so one principal curvature sits at zero with the estimate scattered
    either side of it, and asking for strict convexity of the whole surface
    rejects the tube --- measured on the ABC flow, the flat curvature is 0.16
    of the other in magnitude and its sign splits 259/441. A solid cylinder
    is nevertheless a convex set: a flat direction does not violate
    convexity. Passing the tube axis (the vorticity direction, which on that
    flow aligns with the flat principal direction at ``|cos| = 0.94`` inside
    a basin) restricts the test to the normal section perpendicular to it,
    which is the ordinary planar test in the plane spanned by ``n`` and
    ``t = n x a``. It introduces no tolerance: the degenerate direction is
    identified by the physics rather than by thresholding the curvature it
    is trying to measure. Three dimensions only, the cross-section not being
    a single direction otherwise. Points where ``n`` is parallel to the axis
    have no cross-section and fall back to the full-surface test.

    Returns ``kappa`` (NaN where the gradient is too weak to define it),
    ``indicator`` (``-t'St`` in the plane, ``-lambda_max(S|_T)`` in general,
    or in the weak-gradient regime ``-lambda_max(S)`` -- ``-lambda_max(P'SP)``
    with a rotation plane; positive means convex) and the boolean ``convex``.
    """

    grad = np.asarray(gradient, dtype=float)
    S = np.asarray(curvature, dtype=float)
    n, dim = grad.shape
    if dim < 2:
        raise ValueError(f"level-set convexity needs dim >= 2; got {dim}")
    if S.shape != (n, dim, dim):
        raise ValueError(f"curvature must be {(n, dim, dim)}; got {S.shape}")
    if rotation_plane is not None:
        rotation_plane = np.asarray(rotation_plane, dtype=float)
        if rotation_plane.shape != (n, dim, 2):
            raise ValueError(
                f"rotation_plane must be {(n, dim, 2)}; got "
                f"{rotation_plane.shape}")

    kappa = np.full(n, np.nan)
    indicator = np.full(n, np.nan)
    convex = np.zeros(n, dtype=bool)

    finite = (np.all(np.isfinite(grad), axis=1)
              & np.all(np.isfinite(S.reshape(n, -1)), axis=1))
    if not np.any(finite):
        return {"kappa": kappa, "indicator": indicator, "convex": convex}

    norm = np.linalg.norm(grad, axis=1)
    scale = float(np.nanmedian(norm[finite]))
    strong = finite & (norm > gradient_floor * max(scale, 1e-300))

    if np.any(strong) and dim == 2:
        tangent = np.stack([-grad[strong, 1], grad[strong, 0]], axis=-1)
        tangent = tangent / norm[strong, None]
        quadratic = np.einsum("ni,nij,nj->n", tangent, S[strong], tangent)
        kappa[strong] = -quadratic / norm[strong]
        indicator[strong] = -quadratic
        convex[strong] = quadratic < 0.0
    elif np.any(strong) and rotation_plane is not None:
        # Convexity in the plane the vortex rotates in. Generically the level
        # set crosses that plane transversally and this is the same single
        # scalar the planar case tests; the extended directions -- the tube
        # axis in three dimensions -- are not asked to curve, because being
        # extended along them is what a tube is rather than a failure of
        # coherence.
        leading = _plane_restricted_leading(grad[strong], S[strong],
                                            rotation_plane[strong])
        kappa[strong] = -leading / norm[strong]
        indicator[strong] = -leading
        convex[strong] = leading < 0.0
    elif np.any(strong):
        # d >= 3: the level set is a surface, so convexity is definiteness of
        # the shape operator on the whole tangent plane rather than the sign
        # of one scalar. Restrict S to T = span(n)^perp and ask for
        # lambda_max <= 0 there, which is the manuscript's
        # c = -lambda_max(P grad^2 u P|_T).
        #
        # P S P annihilates n, so its spectrum is {0} u spec(S|_T) and its
        # largest eigenvalue is not spec(S|_T)'s whenever the surface is
        # convex. Pushing the n-direction eigenvalue below every tangential
        # one, by adding c n n' with c under -||S||, recovers lambda_max(S|_T)
        # from a plain eigenvalue solve without ever forming a tangent basis.
        leading = _restricted_leading_eigenvalue(grad[strong], S[strong])
        # kappa is the *smallest* principal curvature, the one that governs
        # convexity; in d = 2 there is only one and this reduces to it.
        kappa[strong] = -leading / norm[strong]
        indicator[strong] = -leading
        convex[strong] = leading < 0.0

    weak = finite & ~strong
    if np.any(weak):
        if rotation_plane is not None:
            # No tangent to speak of, but the rotation plane still is one.
            # Along a tube's axis the gradient is weak everywhere, not at a
            # single core point, and the level sets there are thin cylinders
            # about the axis. Asking every direction at once would ask the
            # axial one to curve -- the full-surface test's mistake over
            # again, in the one branch it had escaped: on the ABC flow it
            # vetoed the strongest tube in the box at its second member,
            # whose Hessian was negative definite on P and +0.14 along the
            # axis. So ask every direction *in P* at once, none along it.
            block = np.einsum("nia,nij,njb->nab", rotation_plane[weak],
                              S[weak], rotation_plane[weak])
            leading = np.linalg.eigvalsh(block)[:, -1]
        else:
            # No tangent to speak of; ask every direction at once.
            leading = np.linalg.eigvalsh(S[weak])[:, -1]
        indicator[weak] = -leading
        convex[weak] = leading < 0.0
    return {"kappa": kappa, "indicator": indicator, "convex": convex}


def convex_vortices(positions: np.ndarray, values: np.ndarray,
                    gradient: np.ndarray, curvature: np.ndarray, *,
                    normalized_tolerance: float = 0.0,
                    gradient_floor: float = 0.05,
                    min_size: int = 4,
                    min_radius: float | None = None,
                    rotation_plane: np.ndarray | None = None,
                    **basin_kwargs) -> dict[str, np.ndarray]:
    """Haller's vortex criterion with no set operations anywhere.

    Same definition as :func:`coherent_vortices` --- a local maximum of LAVD
    with the outermost closed *convex* level set around it --- reached without
    extracting a level set, taking a convex hull, or estimating an area.

    The reduction that removes them: the outermost convex level set is the
    largest one enclosing no non-convex point, so its level is just the highest
    value at which convexity fails,

        ``L* = max{ u(x) : x in the basin, level set at x not convex }``

    and the vortex is everything above ``L*`` inside that basin that is
    connected to the core. A maximum over tracers replaces the walk over
    candidate contours.

    "Connected to the core" is part of the definition, not an extra: the
    boundary is a closed level set *surrounding the maximum*. A basin can hold
    a secondary peak too weak to be its own basin, and the tracers around it
    also lie above ``L*``; without the restriction they were labelled as part
    of the vortex, which then came out in several pieces and so was not
    convex. Connectivity is read off the same neighbour graph the basins are
    built on (``k_neighbors``), so nothing new is tuned.

    ``rotation_plane`` passes a per-tracer plane to :func:`level_set_convexity`,
    which then tests convexity of the cross-section in it rather than of the
    whole level surface, in the weak-gradient regime as much as the strong
    one. Use it in three dimensions whenever the vortices are tubes: a tube
    is flat along its axis, and the full-surface test rejects it for that
    alone. The vorticity's orthogonal complement is the natural choice
    (:func:`rotation_plane_from_vorticity`) and needs no threshold.

    ``normalized_tolerance`` admits slight non-convexity the way Haller's
    convexity deficiency does, but in a form that transfers between
    discretisations: ``kappa`` carries units of 1/length and the distance ``r``
    to the core supplies the length, so ``kappa * r`` is dimensionless and
    equals 1 for a circular vortex. A deficiency *area ratio* has no such
    normalisation, which is why its threshold has to be recalibrated per grid.

    Returns ``label`` (vortex index, ``-1`` outside), ``is_core``, ``level``
    (the boundary's LAVD value), ``kappa_hat`` (the dimensionless curvature at
    each member) and ``n_vortices``.
    """

    points = np.asarray(positions, dtype=float)
    field = np.asarray(values, dtype=float)
    n = points.shape[0]
    convexity = level_set_convexity(gradient, curvature,
                                    gradient_floor=gradient_floor,
                                    rotation_plane=rotation_plane)
    # ``min_size`` has to reach the segmentation too. Without it the basin
    # pass kept its own default of 4 and deleted candidate basins before
    # this function ever saw them, so lowering ``min_size`` here loosened
    # only the second of the two size gates and appeared to do nothing.
    basins = vortex_basins(points, field, min_radius=min_radius,
                           min_size=min_size, **basin_kwargs)

    # The basins' own neighbour graph, for the connectivity of each vortex.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree as _KDTree

    finite = np.where(np.isfinite(field))[0]
    k_graph = int(basin_kwargs.get("k_neighbors", 10))
    _, graph = _KDTree(points[finite]).query(
        points[finite], k=min(k_graph + 1, finite.size))
    graph = finite[np.asarray(graph).reshape(finite.size, -1)[:, 1:]]
    rows = np.repeat(finite, graph.shape[1])
    adjacency = coo_matrix((np.ones(rows.size, dtype=bool),
                            (rows, graph.ravel())), shape=(n, n)).tocsr()

    label = np.full(n, -1, dtype=int)
    level = np.full(n, np.nan)
    kappa_hat = np.full(n, np.nan)
    is_core = np.zeros(n, dtype=bool)

    kept = 0
    for basin in range(basins["n_basins"]):
        members = np.where(basins["label"] == basin)[0]
        if members.size < min_size:
            continue
        core = members[np.argmax(field[members])]
        radius = np.linalg.norm(points[members] - points[core], axis=1)
        with np.errstate(invalid="ignore"):
            scaled = convexity["kappa"][members] * radius
        # A member fails if its level set is not convex, or is convex by less
        # than the tolerance once made dimensionless.
        failed = ~convexity["convex"][members]
        if normalized_tolerance > 0.0:
            failed |= np.isfinite(scaled) & (scaled < normalized_tolerance)
        failed &= members != core            # the core has no tangent to fail

        if np.any(failed):
            boundary = float(np.max(field[members][failed]))
        else:
            boundary = float(np.nanmin(field[members])) - 1.0   # whole basin
        above = field[members] > boundary
        inside = members[above]
        if inside.size < min_size or core not in inside:
            continue
        # Keep the piece that surrounds the core; anything else above the
        # boundary level belongs to a secondary peak, not to this vortex.
        _, piece = connected_components(adjacency[inside][:, inside],
                                        directed=False)
        with_core = piece == piece[np.where(inside == core)[0][0]]
        inside = inside[with_core]
        if inside.size < min_size:
            continue
        label[inside] = kept
        level[inside] = boundary
        kappa_hat[inside] = scaled[above][with_core]
        is_core[core] = True
        kept += 1

    return {"label": label, "is_core": is_core, "level": level,
            "kappa_hat": kappa_hat, "n_vortices": kept}


def vortex_basins(positions: np.ndarray, values: np.ndarray, *,
                  k_neighbors: int = 10, prominence: float = 0.04,
                  floor_quantile: float = 0.3,
                  min_size: int = 4,
                  min_radius: float | None = None,
                  saddle_rule: str = "ascent") -> dict[str, np.ndarray]:
    """Segment a scattered scalar field into basins around its maxima.

    Answers "is this particle inside a region of elevated rotation, and which
    one" **without interpolating anything**.

    **This is not the Haller (2016) vortex.** That definition takes the centre
    to be a local maximum of LAVD -- which is what ``is_core`` returns, so the
    centres do agree -- and the boundary to be the outermost closed *convex*
    LAVD contour around it. What follows is a watershed basin, and the
    difference is not cosmetic:

    * no convexity test is applied, so a basin may be lobed or filamented,
      and excluding exactly that is what "coherent" means in Haller's sense;
    * a basin runs out to the saddle it shares with its neighbour, whereas a
      convex level set usually closes well inside that, so **these regions are
      systematically larger** than the corresponding coherent vortices;
    * the extent is bounded by ``floor_quantile``, an arbitrary cut with no
      counterpart in the objective definition, rather than by convexity.

    The divergence is forced rather than chosen: a contour needs a grid, and
    the point here is to work on scattered trajectories. Reporting a basin as
    a coherent vortex would be a category error, so call it what it is. To
    recover the actual criterion on scattered points, take nested level sets
    within a basin and keep the outermost whose convexity deficiency -- convex
    hull area against an alpha-shape or Voronoi estimate of the point set's
    own area -- stays under threshold.

    Watershed by flooding downward. Visit tracers in order of descending
    ``values``; each starts a component (no visited neighbour), joins one, or
    touches several. The value at which two components meet is the **saddle**
    between them, and

        ``prominence = (peak - saddle) / (field range)``

    decides whether they were ever two vortices. Components that are both
    prominent at their saddle stay separate --- the meeting tracer is a
    watershed boundary --- while a component below the threshold is absorbed
    into its taller neighbour. This is what a bare "greater than all `k`
    neighbours" test lacks, and why that test fires on every ripple: a local
    maximum is not a vortex, a *prominent* one is.

    Flooding stops at ``floor_quantile`` of the field. Without a floor the
    basins grow until they tile the domain, and "inside a vortex" stops meaning
    anything --- a vortex is a region of *elevated* rotation, not merely one
    that drains somewhere.

    Defaults were chosen by measurement rather than taste. Against a dense
    reference on Gulf Stream HYCOM, the previous settings (prominence 0.15,
    floor 0.6, k 12) recovered 14% of the reference vortices from 292 tracers;
    these recover 43% at *higher* precision (0.60 against 0.50). Loosening
    further adds detections without adding matches --- recall saturates at
    0.43 and precision falls --- so this is near the useful limit rather than
    merely looser.

    ``min_size`` is a *count*, so its physical meaning scales with sampling
    density: four tracers is a tiny region on a dense grid and a large one on a
    sparse array. That makes a dense reference and a sparse estimate resolve
    different scales under identical settings, and their counts are then not
    comparable --- the reference finds far more features simply for being
    denser. ``min_radius`` fixes a physical scale instead: a basin must span at
    least that distance from its core, in domain units, whatever the sampling.
    Set it whenever two arrays of different density are being compared.

    Returns ``label`` (basin index per tracer, ``-1`` for none), ``is_core``
    (the peak tracer of each basin), ``prominence`` per basin member, and
    ``n_basins``.
    """

    from scipy.spatial import cKDTree as _KDTree

    points = np.asarray(positions, dtype=float)
    field = np.asarray(values, dtype=float)
    n = points.shape[0]
    label = np.full(n, -1, dtype=int)
    is_core = np.zeros(n, dtype=bool)
    strength = np.full(n, np.nan)
    empty = {"label": label, "is_core": is_core,
             "prominence": strength, "n_basins": 0}

    finite = np.isfinite(field) & np.all(np.isfinite(points), axis=1)
    index = np.where(finite)[0]
    if index.size < k_neighbors + 2:
        return empty

    local = field[finite]
    span = float(np.nanmax(local) - np.nanmin(local))
    if not np.isfinite(span) or span <= 0:
        return empty
    floor = float(np.quantile(local, floor_quantile))

    tree = _KDTree(points[finite])
    _, neighbours = tree.query(points[finite],
                               k=min(k_neighbors + 1, index.size))
    neighbours = np.asarray(neighbours)[:, 1:]

    order = [i for i in np.argsort(-local) if local[i] >= floor]
    parent = np.arange(index.size)
    component = np.full(index.size, -1, dtype=int)   # root id per tracer
    peak_value: dict[int, float] = {}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for node in order:
        labelled = [nb for nb in neighbours[node] if component[nb] >= 0]
        roots = {find(component[nb]) for nb in labelled}
        if not roots:
            component[node] = node
            peak_value[node] = local[node]
            continue
        ranked = sorted(roots, key=lambda r: -peak_value[r])
        tallest = ranked[0]
        # Absorb only the components that are *not* prominent at this saddle.
        # Two prominent components meeting means this tracer is a boundary
        # between two vortices, and they must not be joined.
        for other in ranked[1:]:
            if (peak_value[other] - local[node]) / span < prominence:
                parent[other] = tallest
        if saddle_rule == "tallest":
            component[node] = tallest
        else:
            # Steepest ascent, the watershed rule: a tracer joins the basin
            # it would climb into, which is the one holding its highest
            # labelled neighbour. Awarding it to the *tallest* basin it
            # merely touches starves a secondary peak sitting beside a
            # dominant one -- at sparse density that basin then falls under
            # ``min_size`` and disappears, so a real LAVD maximum is lost
            # for being next to a bigger one.
            component[node] = find(
                component[max(labelled, key=lambda nb: local[nb])])

    roots = np.array([find(component[i]) if component[i] >= 0 else -1
                      for i in range(index.size)])
    kept = []
    for basin in {r for r in roots.tolist() if r >= 0}:
        members = roots == basin
        if members.sum() < min_size:
            continue
        if min_radius is not None:
            peak_local = np.where(members)[0][np.argmax(local[members])]
            extent = np.max(np.linalg.norm(
                points[finite][members] - points[finite][peak_local], axis=1))
            if extent < min_radius:
                continue
        value = (peak_value[basin] - np.nanmin(local[members])) / span
        kept.append((basin, value, members))

    for new_id, (basin, value, members) in enumerate(
            sorted(kept, key=lambda item: -item[1])):
        label[index[members]] = new_id
        strength[index[members]] = value
        peak_local = np.where(members)[0][np.argmax(local[members])]
        is_core[index[peak_local]] = True
    return {"label": label, "is_core": is_core,
            "prominence": strength, "n_basins": len(kept)}


def _alpha_shape_area(points: np.ndarray, alpha: float) -> float:
    """Area of a scattered point set, via an alpha shape.

    The convex hull overestimates a lobed or hollow region badly, which is the
    whole quantity of interest here, so the region's own area has to come from
    the points. Delaunay-triangulate and keep triangles whose circumradius is
    below ``alpha`` times the median point spacing: small triangles tile the
    interior, large ones bridge a concavity or a hole and are dropped.
    """

    from scipy.spatial import Delaunay, cKDTree as _KDTree

    if points.shape[0] < 4:
        return 0.0
    try:
        mesh = Delaunay(points)
    except Exception:                       # degenerate / collinear
        return 0.0
    simplices = points[mesh.simplices]                      # (m, 3, 2)
    a = np.linalg.norm(simplices[:, 1] - simplices[:, 0], axis=1)
    b = np.linalg.norm(simplices[:, 2] - simplices[:, 1], axis=1)
    c = np.linalg.norm(simplices[:, 0] - simplices[:, 2], axis=1)
    area = 0.5 * np.abs(
        (simplices[:, 1, 0] - simplices[:, 0, 0])
        * (simplices[:, 2, 1] - simplices[:, 0, 1])
        - (simplices[:, 2, 0] - simplices[:, 0, 0])
        * (simplices[:, 1, 1] - simplices[:, 0, 1])
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        circumradius = a * b * c / (4.0 * area)
    spacing = float(np.median(_KDTree(points).query(points, k=2)[0][:, 1]))
    keep = np.isfinite(circumradius) & (circumradius <= alpha * spacing)
    return float(area[keep].sum())


def coherent_vortices(positions: np.ndarray, values: np.ndarray, *,
                      convexity_deficiency: float = 0.15,
                      n_levels: int = 24, alpha: float = 2.5,
                      min_size: int = 8,
                      **basin_kwargs) -> dict[str, np.ndarray]:
    """Haller's LAVD vortex criterion, evaluated on scattered points.

    A rotationally coherent Lagrangian vortex (Haller et al. 2016) is a local
    maximum of LAVD together with the **outermost closed convex level set**
    encircling it. :func:`vortex_basins` supplies the maxima and a containing
    basin; this walks level sets downward inside each basin and keeps the
    outermost whose enclosed region is still convex, which is the part a
    watershed basin does not do.

    Convexity is measured the way Haller measures it, as a *convexity
    deficiency*

        ``(hull area - region area) / region area``

    with the region's own area from an alpha shape of the points rather than
    from a contour --- which is what makes this work without a grid. A basin
    that fails at every level yields no vortex: a filament is not a vortex,
    and returning its basin anyway is the error this function exists to fix.

    ``convexity_deficiency`` is **not** transferable from the grid-based
    literature, where thresholds of 1e-3 to 1e-2 are usual. Those apply to a
    smooth contour; an alpha-shape area from scattered points carries
    discretisation noise far above that, so the default is loose by
    comparison. What is preserved is the criterion, not the number.

    Returns ``label`` (vortex index, ``-1`` outside), ``is_core``, ``level``
    (the LAVD value of each vortex's boundary), ``deficiency`` achieved, and
    ``n_vortices``.
    """

    from scipy.spatial import ConvexHull

    points = np.asarray(positions, dtype=float)
    field = np.asarray(values, dtype=float)
    n = points.shape[0]
    basins = vortex_basins(points, field, **basin_kwargs)

    label = np.full(n, -1, dtype=int)
    level = np.full(n, np.nan)
    deficiency = np.full(n, np.nan)
    is_core = np.zeros(n, dtype=bool)

    kept = 0
    for basin in range(basins["n_basins"]):
        members = np.where(basins["label"] == basin)[0]
        if members.size < min_size:
            continue
        peak = members[np.argmax(field[members])]
        # Descend from the peak; the first level that is still convex *and*
        # encloses the most points wins, so walk outward and keep the last
        # acceptable one.
        candidates = np.linspace(field[peak], float(np.nanmin(field[members])),
                                 n_levels + 1)[1:]
        best: np.ndarray | None = None
        best_level = np.nan
        best_deficiency = np.nan
        for value in candidates:
            inside = members[field[members] >= value]
            if inside.size < min_size:
                continue
            subset = points[inside]
            try:
                hull = float(ConvexHull(subset).volume)   # 2-D: area
            except Exception:
                continue
            region = _alpha_shape_area(subset, alpha)
            if region <= 0.0:
                continue
            score = (hull - region) / region
            if score <= convexity_deficiency:
                best, best_level, best_deficiency = inside, value, score
        if best is None:
            continue                       # never convex: a filament, not a vortex
        label[best] = kept
        level[best] = best_level
        deficiency[best] = best_deficiency
        is_core[peak] = True
        kept += 1

    return {"label": label, "is_core": is_core, "level": level,
            "deficiency": deficiency, "n_vortices": kept}


def _simple_leading_cauchy_green_eigenvalue(
    values: np.ndarray, *, degeneracy_tol: float
) -> np.ndarray:
    """Return whether the largest Cauchy--Green eigenvalue is usable.

    ``np.linalg.eigh`` orders eigenvalues increasingly, so the only gap that
    controls differentiability of the leading eigenpair is
    ``values[..., -1] - values[..., -2]``. A repeated lower eigenspace is
    harmless: the coupling sum in :func:`ftle_hessian` is invariant over that
    subspace as long as the leading eigenvalue remains simple.
    """

    if not np.isfinite(degeneracy_tol) or degeneracy_tol < 0.0:
        raise ValueError("degeneracy_tol must be finite and non-negative")
    spectrum = np.asarray(values, dtype=float)
    if spectrum.ndim != 2 or spectrum.shape[1] == 0:
        raise ValueError("eigenvalue array must have shape (n, dim) with dim >= 1")
    lam = spectrum[:, -1]
    simple = lam > 0.0
    # There is no competing eigenvector in one dimension.
    if spectrum.shape[1] == 1:
        return simple
    leading_gap = lam - spectrum[:, -2]
    return simple & (
        leading_gap > degeneracy_tol * np.maximum(lam, 1.0e-300)
    )


def ftle_gradient(F: np.ndarray, hessian: np.ndarray, horizon: float,
                  *, degeneracy_tol: float = 1.0e-8) -> np.ndarray:
    """Spatial gradient of the FTLE field, from a composed jet.

    What the second-order tensor buys. The FTLE is
    :math:`\\sigma = \\ln\\lambda_{\\max}(C) / 2T` with :math:`C = F^\\top F`,
    so its gradient needs :math:`\\partial F/\\partial x_0`, which is exactly
    the composed Hessian. First-order eigenvalue perturbation gives

    .. math::

        \\frac{\\partial\\sigma}{\\partial x_k}
        = \\frac{1}{2T\\lambda}\\,\\xi^\\top
          \\Big[H_{\\cdot\\cdot k}^\\top F + F^\\top H_{\\cdot\\cdot k}\\Big]\\xi ,

    with :math:`\\xi` the unit eigenvector of the leading eigenvalue.

    The usual route to this is to evaluate FTLE on a dense grid and finite
    difference it, which needs the grid. This needs only the tracers, which is
    the point: it is available exactly where LGR is and finite differencing is
    not. LCS ridges are defined by the gradient and Hessian of this field --
    the ridge *test* additionally needs :math:`\\nabla^2\\sigma`, hence the
    third-order tensor, which ``jet_order=3`` supplies.

    ``F`` is ``(n, dim, dim)`` and ``hessian`` is ``(n, dim, dim, dim)`` with
    the last two axes the derivative axes, as :meth:`ComposedResult.derivatives`
    returns them. Returns ``(n, dim)``.

    NaN where the leading and second-leading Cauchy--Green eigenvalues are
    closer than ``degeneracy_tol`` in relative terms: the perturbation formula
    assumes a simple leading eigenvalue. This is distinct from the full
    spectral spread in three or more dimensions: a spectrum such as
    ``(lambda, lambda, lambda_min)`` has a degenerate leading direction even
    when its smallest eigenvalue is far away. Reporting a number there would
    be inventing a direction the data do not determine.
    """

    arr = np.asarray(F, dtype=float)
    hess = np.asarray(hessian, dtype=float)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2]:
        raise ValueError(f"F must have shape (n, dim, dim); got {arr.shape}")
    n, dim = arr.shape[0], arr.shape[-1]
    if hess.shape != (n, dim, dim, dim):
        raise ValueError(
            f"hessian must be {(n, dim, dim, dim)}; got {hess.shape}"
        )

    out = np.full((n, dim), np.nan)
    finite = (np.all(np.isfinite(arr.reshape(n, -1)), axis=1)
              & np.all(np.isfinite(hess.reshape(n, -1)), axis=1))
    if not np.any(finite):
        return out

    C = np.einsum("nki,nkj->nij", arr[finite], arr[finite])
    values, vectors = np.linalg.eigh(C)
    lam = values[:, -1]
    xi = vectors[:, :, -1]

    # dC/dx_k = H_k^T F + F^T H_k, and xi^T (A + A^T) xi = 2 xi^T A xi.
    dlam = 2.0 * np.einsum("ni,nmik,nmj,nj->nk", xi, hess[finite], arr[finite], xi)

    simple = _simple_leading_cauchy_green_eigenvalue(
        values, degeneracy_tol=degeneracy_tol
    )
    gradient = np.full((int(finite.sum()), dim), np.nan)
    gradient[simple] = (dlam[simple]
                        / (2.0 * abs(float(horizon)) * lam[simple, None]))
    out[finite] = gradient
    return out


def _cauchy_green_derivatives(F, hessian, third):
    """``dC/dx`` and (optionally) ``d2C/dx2`` for ``C = F^T F``."""

    dC = (np.einsum("nmik,nmj->nijk", hessian, F)
          + np.einsum("nmi,nmjk->nijk", F, hessian))
    if third is None:
        return dC, None
    d2C = (np.einsum("nmikl,nmj->nijkl", third, F)
           + np.einsum("nmik,nmjl->nijkl", hessian, hessian)
           + np.einsum("nmil,nmjk->nijkl", hessian, hessian)
           + np.einsum("nmi,nmjkl->nijkl", F, third))
    return dC, d2C


def ftle_hessian(F: np.ndarray, hessian: np.ndarray, third: np.ndarray,
                 horizon: float, *, degeneracy_tol: float = 1.0e-8) -> np.ndarray:
    """Spatial Hessian of the FTLE field, from a composed 3-jet.

    What the *third*-order tensor buys, and what the standard ridge test needs.
    Differentiating :func:`ftle_gradient` once more,

    .. math::

        \\frac{\\partial^2\\sigma}{\\partial x_k \\partial x_l}
        = \\frac{1}{2T}\\left[\\frac{\\lambda_{,kl}}{\\lambda}
          - \\frac{\\lambda_{,k}\\lambda_{,l}}{\\lambda^2}\\right],

    where the second-order eigenvalue perturbation of a simple eigenvalue
    couples to the *other* eigenvectors:

    .. math::

        \\lambda_{,kl} = \\xi^\\top C_{,kl}\\, \\xi
          + 2\\sum_{a \\neq \\max}
            \\frac{(\\xi^\\top C_{,k}\\,\\xi_a)(\\xi^\\top C_{,l}\\,\\xi_a)}
                  {\\lambda - \\lambda_a}.

    That coupling term is why this degrades faster than the gradient near
    degeneracy: it carries ``1/(lambda - lambda_a)``, so it blows up exactly
    when the leading Cauchy--Green eigenvalue meets the second-leading one.
    Same NaN guard as
    :func:`ftle_gradient`, and it bites more often here.

    ``third`` is ``(n, dim, dim, dim, dim)`` --- degree 3 of
    :meth:`ComposedResult.derivatives`, which needs ``jet_order >= 3``.
    Returns ``(n, dim, dim)``, symmetric.
    """

    arr = np.asarray(F, dtype=float)
    hess = np.asarray(hessian, dtype=float)
    tri = np.asarray(third, dtype=float)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2]:
        raise ValueError(f"F must have shape (n, dim, dim); got {arr.shape}")
    n, dim = arr.shape[0], arr.shape[-1]
    if hess.shape != (n, dim, dim, dim):
        raise ValueError(
            f"hessian must be {(n, dim, dim, dim)}; got {hess.shape}"
        )
    if tri.shape != (n, dim, dim, dim, dim):
        raise ValueError(
            f"third must be {(n, dim, dim, dim, dim)}; got {tri.shape}"
        )

    out = np.full((n, dim, dim), np.nan)
    finite = (np.all(np.isfinite(arr.reshape(n, -1)), axis=1)
              & np.all(np.isfinite(hess.reshape(n, -1)), axis=1)
              & np.all(np.isfinite(tri.reshape(n, -1)), axis=1))
    if not np.any(finite):
        return out

    F_ok, H_ok, T_ok = arr[finite], hess[finite], tri[finite]
    C = np.einsum("nki,nkj->nij", F_ok, F_ok)
    values, vectors = np.linalg.eigh(C)
    lam = values[:, -1]
    xi = vectors[:, :, -1]

    dC, d2C = _cauchy_green_derivatives(F_ok, H_ok, T_ok)
    dlam = np.einsum("ni,nijk,nj->nk", xi, dC, xi)
    d2lam = np.einsum("ni,nijkl,nj->nkl", xi, d2C, xi)

    simple = _simple_leading_cauchy_green_eigenvalue(
        values, degeneracy_tol=degeneracy_tol
    )

    # Coupling to the other eigenvectors. In 2-D this is a single term.
    projected = np.einsum("ni,nijk,nja->nak", xi, dC, vectors)   # (n, dim, dim)
    gap = lam[:, None] - values                                  # (n, dim)
    weight = np.zeros_like(gap)
    other = np.ones_like(gap, dtype=bool)
    other[:, -1] = False
    np.divide(
        2.0,
        gap,
        out=weight,
        where=other & simple[:, None] & (np.abs(gap) > 0),
    )
    d2lam = d2lam + np.einsum("nak,nal,na->nkl", projected, projected, weight)

    period = 2.0 * abs(float(horizon))
    result = np.full((int(finite.sum()), dim, dim), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        curvature = (d2lam / lam[:, None, None]
                     - dlam[:, :, None] * dlam[:, None, :] / lam[:, None, None] ** 2)
    result[simple] = curvature[simple] / period
    out[finite] = result
    return out


def ftle_ridges(positions: np.ndarray, ftle: np.ndarray, curvature: np.ndarray,
                *, k_neighbors: int = 16, strength_quantile: float = 0.6,
                alignment: float = 0.5) -> dict[str, np.ndarray]:
    """Second-derivative ridge test, evaluated at scattered points.

    A ridge of a scalar field is where the field is a maximum along the
    direction of strongest negative curvature: with ``n`` the eigenvector of
    the smallest eigenvalue of :math:`\\nabla^2\\sigma`,

        ``grad(sigma) . n = 0``   and   ``n^T grad^2(sigma) n < 0``.

    The first condition defines a *curve*, and scattered points do not land on
    curves. Testing ``|grad(sigma).n|`` against a tolerance is the obvious
    workaround and it does not work: a ridge is measure zero, so almost no
    tracer passes, and the detections come out as isolated dots rather than a
    structure. (Measured on the double gyre: fewer than 50 of 4000 tracers.)

    So the crest condition is applied the way a discrete sample can actually
    support it --- as a **transverse local maximum**. A tracer is on a ridge if
    its own ``sigma`` exceeds that of its neighbours on *both* sides along
    ``n``, counting only neighbours whose offset is within ``arccos(alignment)``
    of the normal. That selects the tracer nearest the crest in each transverse
    slice, which is the best a scattered array can resolve, and it is
    sign-free: checking both sides removes the eigenvector's arbitrary sign.

    ``strength_quantile`` additionally requires the curvature to be among the
    strongest, since ``lambda_min < 0`` holds across most of a smooth field and
    without it every shallow undulation qualifies.

    Returns ``strength`` (``-lambda_min``), ``normal`` (sign arbitrary),
    ``n_transverse`` (how many neighbours actually bracketed the point --- zero
    means the test could not be applied) and the boolean ``is_ridge``.
    """

    from scipy.spatial import cKDTree as _KDTree

    points = np.asarray(positions, dtype=float)
    values = np.asarray(ftle, dtype=float)
    curv = np.asarray(curvature, dtype=float)
    n, dim = points.shape

    strength = np.full(n, np.nan)
    normal = np.full((n, dim), np.nan)
    bracketing = np.zeros(n, dtype=int)
    is_ridge = np.zeros(n, dtype=bool)

    finite = (np.isfinite(values)
              & np.all(np.isfinite(curv.reshape(n, -1)), axis=1)
              & np.all(np.isfinite(points), axis=1))
    if finite.sum() < k_neighbors + 2:
        return {"strength": strength, "normal": normal,
                "n_transverse": bracketing, "is_ridge": is_ridge}

    index = np.where(finite)[0]
    eig_values, eig_vectors = np.linalg.eigh(curv[finite])
    strength[index] = -eig_values[:, 0]
    normal[index] = eig_vectors[:, :, 0]

    tree = _KDTree(points[finite])
    k = min(k_neighbors + 1, int(finite.sum()))
    _, neighbours = tree.query(points[finite], k=k)
    neighbours = np.asarray(neighbours)[:, 1:]

    offset = points[finite][neighbours] - points[finite][:, None, :]
    distance = np.linalg.norm(offset, axis=2)
    projection = np.einsum("nkd,nd->nk", offset, normal[index])
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = projection / np.maximum(distance, 1e-300)

    neighbour_values = values[finite][neighbours]
    centre = values[finite][:, None]
    above = cosine >= alignment
    below = cosine <= -alignment
    bracketing[index] = (above.any(axis=1) & below.any(axis=1)).astype(int) * (
        above.sum(axis=1) + below.sum(axis=1))

    # Strictly greater than every well-aligned neighbour on each side.
    higher_above = np.where(above, centre > neighbour_values, True).all(axis=1)
    higher_below = np.where(below, centre > neighbour_values, True).all(axis=1)
    is_max = above.any(axis=1) & below.any(axis=1) & higher_above & higher_below

    negative = strength[index] > 0
    if np.any(negative):
        cut = np.quantile(strength[index][negative], strength_quantile)
        is_ridge[index] = is_max & negative & (strength[index] >= cut)
    return {"strength": strength, "normal": normal,
            "n_transverse": bracketing, "is_ridge": is_ridge}


def relative_F_error(F: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per-particle ``||F_hat - F_ref||_F / ||F_ref||_F``."""

    est = np.asarray(F, dtype=float)
    ref = np.asarray(reference, dtype=float)
    num = np.linalg.norm(est - ref, axis=(1, 2))
    den = np.linalg.norm(ref, axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den



__all__ = [
    "ComposedResult",
    "IntegrationResult",
    "add_position_noise",
    "compose_deformation",
    "flow_gradient",
    "flow_velocity",
    "ftle_from_F",
    "integrate_particles",
    "relative_F_error",
]
