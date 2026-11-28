"""Batched local deformation estimators.

The per-neighbourhood classes in :mod:`lgr.experimental.regression` are the
readable reference; these solve every neighbourhood at once. A field-scale run
composes short-time gradients over hundreds of intervals for thousands of
particles -- several hundred thousand local fits per configuration -- which the
reference loop cannot deliver.

They are an optimization, not a second method:
``tests/test_flow_kernels.py`` and ``tests/test_review_fixes_phase3.py`` pin
them against the reference classes under weighting, both GP prior means and
every kernel family.

This module used to live in ``lgr.experiments.flow_kernels``, where it was
reachable only from figure code even though it is the fastest correct
implementation the package has. It now backs the public
:func:`lgr.fit_library_deformation` and
:func:`lgr.fit_anchored_gp_deformation` as well.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from lgr.regression.weights import (
    WeightSpec,
    degree_penalty,
    neighbourhood_weight_matrix,
    psd_matrix_sqrt,
    weight_matrix_effective_sample_size,
    weighted_residual_rms,
)


def _normalize_by_initial_radius(residual: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Return the manuscript residual ``rho / h`` where the radius is valid."""

    value = np.asarray(residual, dtype=float)
    radius = np.asarray(h, dtype=float)
    out = np.full(np.broadcast_shapes(value.shape, radius.shape), np.nan, dtype=float)
    np.divide(value, radius, out=out,
              where=np.isfinite(radius) & (radius > 0.0))
    return out


def polynomial_terms(dim: int, order: int) -> tuple[tuple[int, ...], ...]:
    """Degree-ascending monomial exponents, matching ``PolynomialBasis``."""

    def of_degree(d: int, degree: int) -> list[tuple[int, ...]]:
        if d == 1:
            return [(degree,)]
        terms: list[tuple[int, ...]] = []
        for value in range(degree, -1, -1):
            for tail in of_degree(d - 1, degree - value):
                terms.append((value, *tail))
        return terms

    out: list[tuple[int, ...]] = []
    for degree in range(1, order + 1):
        out.extend(of_degree(dim, degree))
    return tuple(out)


def batched_polynomial_deformation(
    dx0: np.ndarray,
    dx1: np.ndarray,
    *,
    order: int,
    mask: np.ndarray | None = None,
    ridge: float = 0.0,
    condition_threshold: float = 1.0e12,
    min_dof: int = 1,
    weight_kernel: WeightSpec = None,
    bandwidth: float = 1.0,
    penalty_growth: float = 1.0,
    return_residual_vectors: bool = False,
) -> dict[str, np.ndarray]:
    """Fit ``order``-degree local models for many neighbourhoods at once.

    Parameters
    ----------
    dx0, dx1
        Relative neighbour displacements, shape ``(n_centers, k, dim)``.
    mask
        Optional ``(n_centers, k)`` boolean marking usable neighbours.
    weight_kernel
        A named radial kernel, a per-neighbour vector, or a finite symmetric
        positive-semidefinite weight matrix.  A vector means
        ``W = diag(w)``; a full matrix is used directly in both the fit and
        the residual quadratic form.
    min_dof
        Residual degrees of freedom required for validity, matching
        :class:`~lgr.experimental.regression.LibraryDeformationRegression`.
        With ``K == P`` the fit interpolates and its residual is identically
        zero regardless of gradient accuracy, so the default of 1 requires
        ``K > P``.

    Returns a dict with ``F`` ``(n, dim, dim)``, ``valid`` ``(n,)``,
    ``residual`` ``(n,)`` (RMS, physical units), ``dof_residual`` ``(n,)``
    (the same residual divided by ``sqrt(K - P)`` rather than ``sqrt(K)``, so
    it is comparable across library orders), ``length_scale`` ``(n,)`` and
    ``condition`` ``(n,)``.

    Solves the scaled normal equations rather than a least-squares
    factorization per neighbourhood. Scaling by the RMS radius keeps the design
    ``O(1)``, so for the low orders used here the squared conditioning of the
    normal equations is not a practical concern -- and the conditioning that is
    reported is the design's, not the Gram matrix's, so it stays comparable
    with the reference implementation.
    """

    a0 = np.asarray(dx0, dtype=float)
    a1 = np.asarray(dx1, dtype=float)
    if a0.shape != a1.shape or a0.ndim != 3:
        raise ValueError("dx0 and dx1 must both have shape (n_centers, k, dim)")
    n, k, dim = a0.shape
    terms = polynomial_terms(dim, order)
    n_terms = len(terms)

    if mask is None:
        mask = np.ones((n, k), dtype=bool)
    mask = np.asarray(mask, dtype=bool) & np.all(np.isfinite(a0), axis=2) \
        & np.all(np.isfinite(a1), axis=2)
    mask_weights = mask.astype(float)[:, :, None]
    counts = mask.sum(axis=1)

    a0 = np.where(np.isfinite(a0), a0, 0.0)
    a1 = np.where(np.isfinite(a1), a1, 0.0)

    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.sqrt(np.sum(np.sum((a0 * mask_weights) ** 2, axis=2), axis=1)
                    / np.maximum(counts, 1))
    good_h = np.isfinite(h) & (h > np.finfo(float).eps)
    h_safe = np.where(good_h, h, 1.0)

    xi = a0 / h_safe[:, None, None]
    exponents = np.asarray(terms, dtype=int)                       # (P, dim)
    psi = np.prod(xi[:, :, None, :] ** exponents[None, None, :, :], axis=3)

    # A masked neighbour must have no influence through either a diagonal
    # weight or an off-diagonal coupling, hence M W M rather than merely a
    # zeroed diagonal.  Congruence by M preserves positive semidefiniteness.
    weight_matrix = neighbourhood_weight_matrix(
        xi, weight_kernel, bandwidth=bandwidth
    )
    weight_matrix = (
        mask[:, :, None].astype(float)
        * weight_matrix
        * mask[:, None, :].astype(float)
    )
    weight_total = np.trace(weight_matrix, axis1=1, axis2=2)
    n_effective = weight_matrix_effective_sample_size(weight_matrix)

    # Normal equations for ||W^(1/2)(Psi B - X_1)||_F^2.  Unlike a diagonal
    # shortcut these contractions retain every valid off-diagonal entry of W.
    gram0 = np.einsum("nkp,nkl,nlq->npq", psi, weight_matrix, psi)
    gram = gram0.copy()
    rhs = np.einsum("nkp,nkl,nld->npd", psi, weight_matrix, a1)
    # Psi^T W^2 Psi, the "meat" of the sandwich covariance below.
    weight_square = weight_matrix @ weight_matrix
    meat_gram = np.einsum("nkp,nkl,nlq->npq", psi, weight_square, psi)
    if ridge > 0.0:
        gamma = degree_penalty(terms, penalty_growth)
        # The manuscript's penalty is gamma * n * tr(B N B^T), scaled by the
        # neighbour count so that gamma is independent of it; N = Gamma^2.
        gram = gram + (ridge * counts)[:, None, None] * np.diag(gamma**2)[None, :, :]

    # Gram conditioning; the design condition is its square root.
    with np.errstate(invalid="ignore", divide="ignore"):
        singular = np.linalg.svd(gram, compute_uv=False)
        condition = np.sqrt(singular[:, 0] / np.maximum(singular[:, -1], 0.0))

    solvable = good_h & (n_effective >= n_terms + max(0, int(min_dof))) \
        & np.isfinite(condition) & (condition <= condition_threshold)

    coefficients = np.full((n, n_terms, dim), np.nan)
    if np.any(solvable):
        try:
            coefficients[solvable] = np.linalg.solve(gram[solvable], rhs[solvable])
        except np.linalg.LinAlgError:
            # The gate above is on the *design* condition, but what is solved
            # here is the normal equations, whose condition is its square. A
            # design condition of 1e12 therefore admits a Gram matrix at 1e24,
            # which `solve` can legitimately refuse -- and because it is
            # batched, one degenerate neighbourhood takes the whole interval
            # down with it. Real gridded currents produce such neighbourhoods
            # routinely; smooth analytic flows essentially never do, which is
            # why this only showed up on measured data.
            #
            # `pinv` is the same least-squares answer where `solve` would have
            # worked, so nothing well-conditioned changes; it just does not
            # throw on the rest.
            coefficients[solvable] = np.linalg.pinv(gram[solvable]) @ rhs[solvable]

    # Linear block: the first `dim` terms are exactly e_1 ... e_dim, whose
    # derivative at the origin is the identity, so F is that block over h.
    F = np.full((n, dim, dim), np.nan)
    F[solvable] = np.moveaxis(coefficients[solvable, :dim, :], 1, 2) / h_safe[solvable, None, None]

    predicted = np.einsum("nkp,npd->nkd", psi, np.nan_to_num(coefficients))
    residual_vectors = a1 - predicted
    # rho^2 = tr(R^T W R) / tr(W), reducing exactly to the old weighted
    # sum of per-neighbour residual norms when W is diagonal.
    weighted_sse = np.einsum(
        "nkd,nkl,nld->n", residual_vectors, weight_matrix, residual_vectors
    )
    residual = weighted_residual_rms(residual_vectors, weight_matrix)

    valid = solvable & np.all(np.isfinite(F.reshape(n, -1)), axis=1)
    F[~valid] = np.nan
    residual = np.where(valid, residual, np.nan)
    # Residual corrected for the parameters the fit consumed: divide by the
    # residual degrees of freedom K - P instead of by K. Without this a
    # degree-4 library (14 terms in 2D) reports a systematically smaller
    # residual than a linear one (2 terms) on identical data, so residual
    # comparisons *between orders* -- which is what model selection does --
    # are biased toward the richer library.
    dof = n_effective - float(n_terms)
    with np.errstate(invalid="ignore", divide="ignore"):
        dof_scale = np.sqrt(
            np.where(dof > 0.0, n_effective / np.maximum(dof, 1e-300), np.nan)
        )

    # Gradient variance, batched. Same sandwich as
    # `lgr.experimental.regression._library_derivative_variance`: the
    # coefficient covariance pushed through the (linear, deterministic)
    # derivative extraction, with the smoother's residual degrees of freedom
    # rather than the naive n - P, which understates sigma_F under weighting.
    with np.errstate(invalid="ignore", divide="ignore"):
        gram_inv = np.linalg.pinv(gram)
        smoother_dof = (
            weight_total
            - 2.0 * np.trace(gram_inv @ meat_gram, axis1=1, axis2=2)
            + np.trace(gram_inv @ gram0 @ gram_inv @ meat_gram, axis1=1, axis2=2)
        )
        sigma2 = np.where(
            smoother_dof > 0.0,
            np.maximum(weighted_sse, 0.0)
            / (float(dim) * np.maximum(smoother_dof, 1e-300)),
            np.nan,
        )
        cov = sigma2[:, None, None] * (gram_inv @ meat_gram @ gram_inv)
        d1 = np.zeros((dim, n_terms))
        d1[:, :dim] = np.eye(dim)          # first `dim` terms are e_1 .. e_dim
        d1_var = np.einsum("ap,npq,aq->na", d1, cov, d1) / h_safe[:, None] ** 2
        F_variance = np.broadcast_to(
            np.maximum(d1_var, 0.0)[:, None, :], (n, dim, dim)
        ).copy()
    F_variance[~valid] = np.nan
    out = {
        "F": F,
        "valid": valid,
        "residual": residual,
        "dof_residual": residual * dof_scale,
        # The manuscript's rho-tilde is exactly rho / h, using the initial
        # RMS neighbourhood radius. A final-displacement scale would fold
        # local stretching into a fit diagnostic.
        "normalized_residual": _normalize_by_initial_radius(residual, h),
        "normalized_dof_residual": _normalize_by_initial_radius(
            residual * dof_scale, h
        ),
        "effective_dof": np.full(n, float(n_terms)),
        "effective_sample_size": n_effective,
        "F_variance": F_variance,
        "length_scale": np.where(good_h, h, np.nan),
        "condition": condition,
        "neighbor_count": counts,
        # Scaled-coordinate coefficients (n, P, dim); together with
        # ``length_scale`` they let callers evaluate the fitted local model at
        # new points -- the bootstrap needs this for out-of-bag residuals.
        "coefficients": coefficients,
        # ``weights`` is retained as the diagonal for legacy consumers.
        # ``weight_matrix`` is the authoritative object for a non-diagonal W.
        "weights": np.diagonal(weight_matrix, axis1=1, axis2=2),
        "weight_matrix": weight_matrix,
    }
    if return_residual_vectors:
        out["residual_vectors"] = residual_vectors
    return out


#: GP prior means. ``"linear"`` is the production default. It and
#: ``"quadratic"`` fit a polynomial of that degree first -- plain weighted
#: least squares, the same neighbourhood weights, no ridge -- and let the
#: process model the residual from it, so the prior's own jet is added back at
#: extraction. ``"zero"`` and ``"identity"`` remain available for sensitivity
#: studies and backwards-compatible reproductions.
PRIOR_MEANS: tuple[str, ...] = ("zero", "identity", "linear", "quadratic")
_POLYNOMIAL_PRIOR_ORDER: dict[str, int] = {"linear": 1, "quadratic": 2}


def _polynomial_hessian(
    coefficients: np.ndarray,
    terms: Sequence[tuple[int, ...]],
    length_scale: np.ndarray,
) -> np.ndarray:
    """``D^2`` of fitted polynomials at the origin, ``(n, dim, dim, dim)``.

    ``coefficients`` is ``(n, P, dim)`` in scaled coordinates. Entry
    ``[m, a, b]`` is ``alpha! c_{alpha, m} / h^2`` with ``alpha = e_a + e_b``:
    the degree-2 block read off with its multi-index factorial -- 2 on the
    diagonal, 1 off it -- which is the relabelling the paper's polynomial
    extraction formula reduces to.
    """

    n, _, dim = coefficients.shape
    index = {term: i for i, term in enumerate(terms)}
    out = np.zeros((n, dim, dim, dim))
    for a in range(dim):
        for b in range(dim):
            alpha = [0] * dim
            alpha[a] += 1
            alpha[b] += 1
            i = index.get(tuple(alpha))
            if i is None:
                continue
            out[:, :, a, b] = (2.0 if a == b else 1.0) * coefficients[:, i, :]
    return out / length_scale[:, None, None, None] ** 2


def _evaluate_polynomial_prior(
    points: np.ndarray,
    coefficients: np.ndarray,
    length_scale: np.ndarray,
    order: int,
) -> np.ndarray:
    """The polynomial prior mean at raw displacements ``points`` ``(n, q, dim)``."""

    dim = points.shape[2]
    exponents = np.asarray(polynomial_terms(dim, order), dtype=int)
    xi = points / length_scale[:, None, None]
    psi = np.prod(xi[:, :, None, :] ** exponents[None, None, :, :], axis=3)
    return np.einsum("nqp,npd->nqd", psi, coefficients)


def _fit_polynomial_prior(
    a0: np.ndarray,
    a1: np.ndarray,
    *,
    order: int,
    condition_threshold: float,
    weight_kernel: WeightSpec,
    bandwidth: float,
) -> dict[str, np.ndarray]:
    """Fit the polynomial prior mean the GP models the residual from.

    No ridge, deliberately: a plain weighted least-squares polynomial transforms
    exactly under a Euclidean frame change, which is what makes the GP built
    on it frame-equivariant (a ridge on the quadratic block would need the
    apolar penalty to keep that). The neighbourhood must therefore support the
    fit outright -- ``P + 1`` effective neighbours, 3 and 6 in 2-D, 4 and 10
    in 3-D -- and where it cannot, the neighbourhood is invalid rather than
    silently fitted with a different prior.

    Returns the mean at the neighbours, the prior's own jet (gradient and, at
    order 2, Hessian), validity, and what evaluates the mean at new points.
    """

    fit = batched_polynomial_deformation(
        a0, a1, order=order, ridge=0.0,
        condition_threshold=condition_threshold,
        weight_kernel=weight_kernel, bandwidth=bandwidth,
    )
    n, _, dim = a0.shape
    h = fit["length_scale"]
    h_safe = np.where(np.isfinite(h) & (h > 0.0), h, 1.0)
    coefficients = np.nan_to_num(fit["coefficients"])
    terms = polynomial_terms(dim, order)
    hessian = (_polynomial_hessian(coefficients, terms, h_safe) if order >= 2
               else np.zeros((n, dim, dim, dim)))
    return {
        "mean": _evaluate_polynomial_prior(a0, coefficients, h_safe, order),
        "F": np.nan_to_num(fit["F"]),
        "hessian": hessian,
        "valid": fit["valid"],
        "coefficients": coefficients,
        "length_scale": h_safe,
        "order": order,
    }


def batched_anchored_gp_deformation(
    dx0: np.ndarray,
    dx1: np.ndarray,
    *,
    kernel_length_scale: float = 1.0,
    signal_variance: float = 1.0,
    ridge: float = 1.0e-10,
    condition_threshold: float = 1.0e12,
    prior_mean: str = "linear",
    return_coefficients: bool = False,
    kernel: str = "rbf",
    rq_alpha: float = 1.0,
    weight_kernel: WeightSpec = None,
    bandwidth: float = 1.0,
    jet_order: int = 1,
) -> dict[str, np.ndarray]:
    """Fit anchored-RBF GP local models for many neighbourhoods at once.

    The batched equivalent of
    :class:`~lgr.experimental.regression.AnchoredGPDeformationRegression`
    with ``compute_hessian=False`` and ``compute_uncertainty=False``,
    validated against it in ``tests/test_flow_kernels.py``. Masked/partial
    neighbourhoods are not supported here: rows of a kernel matrix cannot be
    zeroed the way design rows can, so callers with missing neighbours should
    fall back to the per-neighbourhood reference implementation.

    ``prior_mean`` selects the GP mean function and defaults to ``"linear"``
    here and in the reference class. The GP fits the deviation of the data
    from the mean, and the mean's own jet is added back at extraction:

    * ``"linear"`` -- the first-order LGR fit of the same neighbourhood
      (weighted least squares, no ridge). It is exact on affine maps and
      frame-equivariant under a time-dependent rotation, so it is the
      manuscript and figure default.
    * ``"quadratic"`` -- the corresponding second-order fit, for a
      sensitivity study when the neighbourhood supports its larger trend.
    * ``"identity"`` and ``"zero"`` -- fixed trends retained for controlled
      comparisons with earlier formulations. The identity trend is not a
      two-point object under a time-dependent frame rotation, while a
      zero-mean GP must learn the full local map.

    Uses one batched SVD of the regularized kernel for both the rank and the
    condition gate -- the reference implementation computes two separate SVDs
    per fit, which its own profiling showed costs more than the solve.

    ``weight_kernel`` also accepts a full PSD matrix ``W``.  The GP then
    minimizes the same quadratic data term as the polynomial estimator,
    ``||W^(1/2) (Y - f)||_F^2``.  This form remains valid for singular W;
    it avoids requiring an inverse weight matrix.
    """

    if prior_mean not in PRIOR_MEANS:
        raise ValueError(f"unknown prior_mean: {prior_mean!r}")

    a0 = np.asarray(dx0, dtype=float)
    a1 = np.asarray(dx1, dtype=float)
    if a0.shape != a1.shape or a0.ndim != 3:
        raise ValueError("dx0 and dx1 must both have shape (n_centers, k, dim)")
    n, k, dim = a0.shape

    finite = np.all(np.isfinite(a0.reshape(n, -1)), axis=1) \
        & np.all(np.isfinite(a1.reshape(n, -1)), axis=1)
    a0 = np.where(np.isfinite(a0), a0, 0.0)
    a1 = np.where(np.isfinite(a1), a1, 0.0)
    # The GP sees the data less the prior mean; the prior's jet is restored
    # at extraction below.
    prior = None
    prior_valid = np.ones(n, dtype=bool)
    if prior_mean == "identity":
        a1 = a1 - a0
    elif prior_mean in _POLYNOMIAL_PRIOR_ORDER:
        prior = _fit_polynomial_prior(
            a0, a1, order=_POLYNOMIAL_PRIOR_ORDER[prior_mean],
            condition_threshold=condition_threshold,
            weight_kernel=weight_kernel, bandwidth=bandwidth,
        )
        a1 = a1 - prior["mean"]
        prior_valid = prior["valid"]

    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.sqrt(np.mean(np.sum(a0**2, axis=2), axis=1))
    good_h = np.isfinite(h) & (h > np.finfo(float).eps)
    h_safe = np.where(good_h, h, 1.0)
    xi = a0 / h_safe[:, None, None]

    # Anchored kernel: kappa0(a, b) = kappa(a, b) - kappa(a, 0) - kappa(0, b) + sv.
    sq_pair = np.sum((xi[:, :, None, :] - xi[:, None, :, :]) ** 2, axis=3)
    sq_zero = np.sum(xi**2, axis=2)
    profile = dict(kernel_length_scale=kernel_length_scale,
                   signal_variance=signal_variance, rq_alpha=rq_alpha)
    k_pair = _kernel_profile(kernel, sq_pair, **profile)
    k_zero = _kernel_profile(kernel, sq_zero, **profile)
    K0 = k_pair - k_zero[:, :, None] - k_zero[:, None, :] + signal_variance

    # Work in the observation coordinates W^(1/2) Y.  For a positive definite
    # diagonal W this is algebraically identical to K0 + lambda W^-1, but it
    # also handles an arbitrary PSD W (including zero-eigenvalue directions).
    weight_matrix = neighbourhood_weight_matrix(
        xi, weight_kernel, bandwidth=bandwidth
    )
    observation_transform = psd_matrix_sqrt(weight_matrix, validate=False)
    observed_kernel = observation_transform @ K0 @ observation_transform
    weight_total = np.trace(weight_matrix, axis1=1, axis2=2)
    positive_weight = np.isfinite(weight_total) & (weight_total > 0.0)
    n_effective = weight_matrix_effective_sample_size(weight_matrix)

    # The manuscript's ridge is gamma * n.  In the transformed observation
    # coordinates it is ordinary isotropic Tikhonov regularization.
    ridge_eff = ridge * k
    K_reg = observed_kernel + ridge_eff * np.eye(k)[None, :, :]

    singular = np.linalg.svd(K_reg, compute_uv=False)
    rank_tol = singular[:, 0] * k * np.finfo(float).eps
    full_rank = singular[:, -1] > rank_tol
    with np.errstate(invalid="ignore", divide="ignore"):
        condition = singular[:, 0] / np.maximum(singular[:, -1], 0.0)
    # The smoother's trace is tr(W^(1/2) K0 W^(1/2) K_reg^-1), the GP
    # analogue of the number of fitted library terms.  Compute only for
    # nonsingular systems so a rank-deficient, zero-ridge case is reported as
    # invalid rather than throwing while diagnostics are being assembled.
    effective_dof = np.full(n, np.nan)
    if np.any(full_rank):
        effective_dof[full_rank] = np.trace(
            np.linalg.solve(K_reg[full_rank], observed_kernel[full_rank]),
            axis1=1,
            axis2=2,
        )
    # A polynomial prior is fitted from the same data and consumes its term
    # count on top of the smoother's trace; the identity consumes nothing.
    if prior is not None:
        effective_dof = effective_dof + float(prior["coefficients"].shape[1])

    solvable = finite & good_h & positive_weight & full_rank & np.isfinite(condition) \
        & (condition <= condition_threshold) & prior_valid

    alpha = np.full((n, k, dim), np.nan)
    if np.any(solvable):
        beta = np.linalg.solve(
            K_reg[solvable],
            observation_transform[solvable] @ a1[solvable],
        )
        alpha[solvable] = observation_transform[solvable] @ beta

    # F_{m,a} = sum_j alpha[j, m] d1[j, a] / h, with d1 the family's analytic
    # kernel gradient at the origin -- anchoring adds nothing to the first
    # derivative of a smooth stationary kernel there (g'(0) = 0). The prior
    # mean's own gradient is added back: the identity, or the polynomial
    # prior's fitted F.
    d1 = _kernel_d1_at_zero(kernel, xi, **profile)
    F = np.einsum("nkm,nka->nma", np.nan_to_num(alpha), d1) / h_safe[:, None, None]
    if prior_mean == "identity":
        F = F + np.eye(dim)[None, :, :]
    elif prior is not None:
        F = F + prior["F"]

    # Higher derivatives of the posterior mean, on request. The mean is a
    # finite sum of kernels, so `D^m q(0) = sum_j alpha_j D^m kappa(0, z_j)`
    # -- the same contraction as F against a higher kernel derivative. An
    # identity or linear prior mean contributes nothing above degree 1; the
    # quadratic prior contributes its Hessian and nothing above degree 2.
    hessian = third = None
    if jet_order >= 2:
        d2 = _kernel_d2_at_zero(kernel, xi, **profile)
        hessian = (np.einsum("nkm,nkab->nmab", np.nan_to_num(alpha), d2)
                   / h_safe[:, None, None, None] ** 2)
        if prior is not None:
            hessian = hessian + prior["hessian"]
        hessian[~solvable] = np.nan
    if jet_order >= 3:
        d3 = _kernel_d3_at_zero(kernel, xi, **profile)
        third = (np.einsum("nkm,nkabc->nmabc", np.nan_to_num(alpha), d3)
                 / h_safe[:, None, None, None, None] ** 3)
        third[~solvable] = np.nan

    predicted = np.einsum("nkj,njd->nkd", K0, np.nan_to_num(alpha))
    residual_vectors = a1 - predicted
    residual = weighted_residual_rms(residual_vectors, weight_matrix)

    valid = solvable & np.all(np.isfinite(F.reshape(n, -1)), axis=1)
    F[~valid] = np.nan
    residual = np.where(valid, residual, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        dof = n_effective - effective_dof
        dof_scale = np.sqrt(
            np.where(dof > 0.0, n_effective / np.maximum(dof, 1e-300), np.nan)
        )
    out = {
        "F": F,
        "valid": valid,
        "residual": residual,
        "dof_residual": residual * dof_scale,
        "normalized_residual": _normalize_by_initial_radius(residual, h),
        "normalized_dof_residual": _normalize_by_initial_radius(
            residual * dof_scale, h
        ),
        "effective_dof": effective_dof,
        "effective_sample_size": n_effective,
        "length_scale": np.where(good_h, h, np.nan),
        "condition": condition,
        "neighbor_count": np.full(n, k),
        "weights": np.diagonal(weight_matrix, axis1=1, axis2=2),
        "weight_matrix": weight_matrix,
    }
    if hessian is not None:
        out["hessian"] = hessian
    if third is not None:
        out["third"] = third
    if return_coefficients:
        # Dual coefficients in scaled coordinates; with ``length_scale`` and
        # the training displacements these evaluate the posterior mean at new
        # points (the optimized-GP selector's held-out predictions). A
        # polynomial prior travels with them, since the mean at a new point is
        # the prior there plus the kernel sum.
        out["alpha"] = alpha
    # What the prior mean was, so that `evaluate_prior_mean` can rebuild the
    # posterior mean at new points from the returned pieces.
    out["prior_mean"] = prior_mean
    if prior is not None:
        out["prior_coefficients"] = prior["coefficients"]
        out["prior_length_scale"] = prior["length_scale"]
        out["prior_order"] = prior["order"]
    return out


def evaluate_prior_mean(fit: Mapping[str, Any], points: np.ndarray) -> np.ndarray:
    """The prior mean of a batched anchored-GP fit at raw displacements.

    ``points`` has shape ``(n_centers, q, dim)``; the result is ``mu`` at
    those points, so that the posterior mean there is ``mu + K_cross @
    alpha`` with the ``alpha`` a ``return_coefficients=True`` fit carries
    (see :func:`_anchored_cross_kernel`). Zero and identity priors need no
    fitted pieces; the polynomial priors travel with the fit. Omitted metadata
    uses the production linear prior.
    """

    kind = str(fit.get("prior_mean", "linear"))
    pts = np.asarray(points, dtype=float)
    if kind == "zero":
        return np.zeros_like(pts)
    if kind == "identity":
        return pts.copy()
    if kind not in _POLYNOMIAL_PRIOR_ORDER:
        raise ValueError(f"unknown prior mean {kind!r}")
    return _evaluate_polynomial_prior(
        pts, np.nan_to_num(fit["prior_coefficients"]),
        np.asarray(fit["prior_length_scale"], dtype=float),
        int(fit["prior_order"]),
    )


def _anchored_cross_kernel(
    xi_query: np.ndarray,
    xi_centers: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
    kernel: str = "rbf",
    rq_alpha: float = 1.0,
) -> np.ndarray:
    """Anchored cross-kernel kappa0(query, centers), batched over cases.

    Shapes: ``xi_query`` (n, q, dim), ``xi_centers`` (n, k, dim) ->
    ``(n, q, k)``.
    """

    profile = dict(kernel_length_scale=kernel_length_scale,
                   signal_variance=signal_variance, rq_alpha=rq_alpha)
    sq_qc = np.sum((xi_query[:, :, None, :] - xi_centers[:, None, :, :]) ** 2, axis=3)
    k_qc = _kernel_profile(kernel, sq_qc, **profile)
    k_q0 = _kernel_profile(kernel, np.sum(xi_query**2, axis=2), **profile)
    k_0c = _kernel_profile(kernel, np.sum(xi_centers**2, axis=2), **profile)
    return k_qc - k_q0[:, :, None] - k_0c[:, None, :] + signal_variance


#: Stationary kernel families with closed-form derivative-at-origin.
#: Matern 1/2 is deliberately absent: its profile has a kink at r = 0
#: (g'(0) != 0), so the anchored first derivative at the origin is not the
#: plain kernel derivative and gradient extraction loses its clean form.
GP_KERNEL_FAMILIES: tuple[str, ...] = ("rbf", "matern32", "matern52", "rational_quadratic")


def _kernel_profile(
    name: str,
    sq_dist: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
    rq_alpha: float = 1.0,
) -> np.ndarray:
    """Kernel value as a function of squared distance, batched.

    Every family is stationary, so the anchored construction
    ``kappa0 = kappa(a,b) - kappa(a,0) - kappa(0,b) + sv`` and the identity
    prior mean carry over unchanged from the RBF case.
    """

    ell = kernel_length_scale
    if name == "rbf":
        return signal_variance * np.exp(-sq_dist / (2.0 * ell**2))
    r = np.sqrt(np.maximum(sq_dist, 0.0))
    if name == "matern32":
        scaled = np.sqrt(3.0) * r / ell
        return signal_variance * (1.0 + scaled) * np.exp(-scaled)
    if name == "matern52":
        scaled = np.sqrt(5.0) * r / ell
        return signal_variance * (1.0 + scaled + scaled**2 / 3.0) * np.exp(-scaled)
    if name == "rational_quadratic":
        return signal_variance * (
            1.0 + sq_dist / (2.0 * rq_alpha * ell**2)
        ) ** (-rq_alpha)
    raise ValueError(f"unknown GP kernel family: {name!r}")


def _kernel_d1_at_zero(
    name: str,
    centers: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
    rq_alpha: float = 1.0,
) -> np.ndarray:
    """Analytic gradient of kappa(., c) at the origin, batched: (n, k, dim).

    For a stationary kernel sv*g(r) the gradient at the origin toward centre c
    is -sv*g'(|c|) c/|c|; every formula below is that expression evaluated in
    closed form. No finite differencing anywhere -- the estimators' derivative
    extraction stays exact-given-coefficients, per the paper's principle. The
    formulas are pinned against central differences in
    tests/test_flow_kernels.py (finite differences belong in the tests, not
    the estimators).
    """

    ell = kernel_length_scale
    norm = np.linalg.norm(centers, axis=-1)          # (n, k)
    if name == "rbf":
        radial = signal_variance * np.exp(-norm**2 / (2.0 * ell**2)) / ell**2
    elif name == "matern32":
        a = np.sqrt(3.0) / ell
        radial = signal_variance * a**2 * np.exp(-a * norm)
    elif name == "matern52":
        a = np.sqrt(5.0) / ell
        radial = signal_variance * (a**2 / 3.0) * (1.0 + a * norm) * np.exp(-a * norm)
    elif name == "rational_quadratic":
        radial = signal_variance * (
            1.0 + norm**2 / (2.0 * rq_alpha * ell**2)
        ) ** (-rq_alpha - 1.0) / ell**2
    else:
        raise ValueError(f"unknown GP kernel family: {name!r}")
    return centers * radial[..., None]


def _kernel_d2_at_zero(
    name: str,
    centers: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
    rq_alpha: float = 1.0,
) -> np.ndarray:
    """Analytic Hessian of the *anchored* kernel at the origin: ``(n, k, d, d)``.

    For the squared exponential, with ``u = z - c`` and ``k = sv e^{-|u|^2/2l^2}``,

        d2 k / dz_a dz_b = k (u_a u_b / l^4 - delta_ab / l^2)

    evaluated at ``z = 0`` where ``u = -c``. Anchoring subtracts ``k(z, 0)``,
    whose Hessian at the origin is ``-sv I / l^2``, so the correction *adds*
    ``sv I / l^2``. (It vanishes for odd orders: a radial kernel's odd
    derivatives at its own centre are zero.)
    """

    if name != "rbf":
        raise NotImplementedError(
            f"second derivatives at the origin are implemented for the "
            f"squared-exponential kernel only; got {name!r}. This is partly a "
            f"smoothness limit rather than an omission -- a Matern kernel of "
            f"order nu is only ceil(nu)-1 times mean-square differentiable, so "
            f"matern32 supports one derivative and matern52 two."
        )
    ell = kernel_length_scale
    dim = centers.shape[-1]
    norm2 = np.sum(centers**2, axis=-1)                       # (n, k)
    k0c = signal_variance * np.exp(-norm2 / (2.0 * ell**2))   # k(0, c)
    outer = centers[..., :, None] * centers[..., None, :]     # (n, k, d, d)
    eye = np.eye(dim)
    return (k0c[..., None, None] * (outer / ell**4 - eye / ell**2)
            + signal_variance * eye / ell**2)


def _kernel_d3_at_zero(
    name: str,
    centers: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
    rq_alpha: float = 1.0,
) -> np.ndarray:
    """Analytic third derivative of the anchored kernel at zero: ``(n,k,d,d,d)``.

    Differentiating the Hessian above once more,

        d3 k / dz_a dz_b dz_c
            = -k u_a u_b u_c / l^6 + k (delta_ac u_b + delta_bc u_a
                                        + delta_ab u_c) / l^4

    and at ``z = 0`` (``u = -c``) both signs flip together:

        = k(0,c) [ c_a c_b c_c / l^6
                   - (delta_ac c_b + delta_bc c_a + delta_ab c_c) / l^4 ]

    Anchoring contributes nothing, this being an odd order. Fully symmetric in
    the three axes, as a third derivative must be.
    """

    if name != "rbf":
        raise NotImplementedError(
            f"third derivatives at the origin are implemented for the "
            f"squared-exponential kernel only; got {name!r}. Only the squared "
            f"exponential is analytic -- no Matern kernel supports three "
            f"mean-square derivatives."
        )
    ell = kernel_length_scale
    dim = centers.shape[-1]
    norm2 = np.sum(centers**2, axis=-1)
    k0c = signal_variance * np.exp(-norm2 / (2.0 * ell**2))

    triple = (centers[..., :, None, None]
              * centers[..., None, :, None]
              * centers[..., None, None, :])                  # c_a c_b c_c
    eye = np.eye(dim)
    delta_terms = (eye[:, None, :][None, None] * centers[..., None, :, None]
                   + eye[None, :, :][None, None] * centers[..., :, None, None]
                   + eye[:, :, None][None, None] * centers[..., None, None, :])
    return k0c[..., None, None, None] * (triple / ell**6 - delta_terms / ell**4)


#: Default hyperparameter candidates for the optimized GP: the fixed operating
#: point's neighbours in the S1 sensitivity ranges, plus large-regularization
#: entries so the selector can respond to observation noise.
#: Every edge of this ladder is load-bearing, and both extensions that
#: suggest themselves have been measured and rejected. Removing sigma = 2.0
#: costs a factor of ~10 on noiseless fits, where a kernel smoother than the
#: whole neighbourhood is genuinely optimal (see
#: test_optimized_gp_is_flat_in_h_and_below_the_fixed_gp). Adding smaller
#: sigmas (0.25, or 0.25 and 0.1) costs a factor of 8-16 on the composed
#: per-frame-noise benchmark (2.8 -> 24 -> 46 median relative DF error):
#: with only a handful of noisy held-out points, the selector cannot tell
#: "locally sharper" from "chasing noise", occasionally rewards a narrow
#: kernel with too little ridge, and 75-step composition amplifies that
#: tail. The coarse low end is implicit regularization of the selection
#: itself; the gain the small rungs offered on sparse measured-ocean arrays
#: was ~4%.
OPTIMIZED_GP_CANDIDATES: tuple[tuple[float, float], ...] = tuple(
    (sigma, lam)
    for sigma in (0.5, 1.0, 2.0)
    for lam in (1.0e-10, 1.0e-6, 1.0e-3, 1.0e-1)
)


def batched_optimized_gp_deformation(
    dx0: np.ndarray,
    dx1: np.ndarray,
    *,
    candidates: Sequence[tuple[float, float]] | None = None,
    holdout_every: int = 4,
    signal_variance: float = 1.0,
    condition_threshold: float = 1.0e12,
    prior_mean: str = "linear",
    jet_order: int = 1,
    weight_kernel: WeightSpec = None,
    bandwidth: float = 1.0,
) -> dict[str, np.ndarray]:
    """Anchored GP with per-neighbourhood hyperparameter selection.

    The outline's "optimized GP" ablation, made affordable at field scale:
    for every candidate ``(kernel_length_scale, regularization)`` pair the GP
    is fitted -- batched -- on a distance-stratified 75% of each neighbourhood
    (every ``holdout_every``-th neighbour held out; neighbours arrive sorted
    by distance, so the held-out set spans the whole radius). The candidate
    with the smallest held-out prediction residual wins *per neighbourhood*,
    and the winner is refitted on the full neighbourhood.

    ``weight_kernel``/``bandwidth`` apply to the candidate fits and to the
    winning refit, exactly as in the fixed-hyperparameter GP. The held-out
    *score* stays an unweighted RMS over the held-out neighbours on purpose:
    the criterion "predict every held-out neighbour equally well" is then
    identical across weighting configurations, and weighting it instead
    would discount exactly the far-field prediction errors the selector
    exists to catch.

    A precomputed full PSD matrix is restricted to the training-index
    principal submatrix for each candidate, then restored for the final refit.

    Cost is ``len(candidates) + 1`` batched GP solves -- roughly an order of
    magnitude over the fixed-hyperparameter GP, which is the point of the
    ablation: what does adaptivity buy, and what does it cost?
    """

    a0 = np.asarray(dx0, dtype=float)
    a1 = np.asarray(dx1, dtype=float)
    if a0.shape != a1.shape or a0.ndim != 3:
        raise ValueError("dx0 and dx1 must both have shape (n_centers, k, dim)")
    n, k, dim = a0.shape
    if k < max(4, holdout_every):
        raise ValueError("optimized GP needs at least holdout_every neighbours")
    raw = tuple(candidates) if candidates is not None else OPTIMIZED_GP_CANDIDATES
    # Backward compatible: (sigma, lam) means RBF; (kernel, sigma, lam) selects
    # the family too.
    pairs = tuple(
        (("rbf",) + tuple(c)) if len(c) == 2 else tuple(c) for c in raw
    )

    hold = (np.arange(k) % holdout_every) == (holdout_every - 1)
    fit_idx = np.where(~hold)[0]
    val_idx = np.where(hold)[0]
    if val_idx.size == 0 or fit_idx.size < 3:
        raise ValueError("holdout split left too few neighbours on one side")

    # A precomputed vector/matrix belongs to the original neighbourhood, so
    # restrict it to each training subset rather than trying to reinterpret a
    # K-by-K object as a weight specification for the smaller cloud.  Named
    # kernels and callables remain coordinate-dependent and are deliberately
    # re-evaluated on the training cloud as before.
    full_weight_matrix = (
        neighbourhood_weight_matrix(a0, weight_kernel, bandwidth=bandwidth)
        if isinstance(weight_kernel, np.ndarray)
        else None
    )
    training_weights = (
        full_weight_matrix[:, fit_idx][:, :, fit_idx]
        if full_weight_matrix is not None
        else weight_kernel
    )

    best_score = np.full(n, np.inf)
    best_candidate = np.full(n, -1, dtype=int)

    for c_idx, (family, sigma, lam) in enumerate(pairs):
        fitted = batched_anchored_gp_deformation(
            a0[:, fit_idx], a1[:, fit_idx],
            kernel_length_scale=sigma, signal_variance=signal_variance,
            ridge=lam, condition_threshold=condition_threshold,
            prior_mean=prior_mean, return_coefficients=True, kernel=family,
            weight_kernel=training_weights, bandwidth=bandwidth,
        )
        h = fitted["length_scale"]
        h_safe = np.where(np.isfinite(h) & (h > 0), h, 1.0)
        xi_centers = a0[:, fit_idx] / h_safe[:, None, None]
        xi_val = a0[:, val_idx] / h_safe[:, None, None]
        K_cross = _anchored_cross_kernel(
            xi_val, xi_centers, kernel=family,
            kernel_length_scale=sigma, signal_variance=signal_variance,
        )
        predicted = np.einsum("nqk,nkd->nqd", K_cross,
                              np.nan_to_num(fitted["alpha"]))
        target = a1[:, val_idx]
        # The held-out prediction is the prior mean there plus the kernel sum.
        if prior_mean == "identity":
            predicted = predicted + a0[:, val_idx]
        elif prior_mean in _POLYNOMIAL_PRIOR_ORDER:
            predicted = predicted + _evaluate_polynomial_prior(
                a0[:, val_idx], fitted["prior_coefficients"],
                fitted["prior_length_scale"], fitted["prior_order"],
            )
        score = np.sqrt(np.mean(np.sum((target - predicted) ** 2, axis=2), axis=1))
        score = np.where(fitted["valid"], score, np.inf)
        better = score < best_score
        best_score[better] = score[better]
        best_candidate[better] = c_idx

    F = np.full((n, dim, dim), np.nan)
    hessian = (np.full((n, dim, dim, dim), np.nan) if jet_order >= 2 else None)
    third = (np.full((n, dim, dim, dim, dim), np.nan) if jet_order >= 3 else None)
    residual = np.full(n, np.nan)
    normalized_residual = np.full(n, np.nan)
    length_scale = np.full(n, np.nan)
    condition = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    chosen_sigma = np.full(n, np.nan)
    chosen_lambda = np.full(n, np.nan)
    chosen_kernel = np.full(n, "", dtype=object)

    for c_idx, (family, sigma, lam) in enumerate(pairs):
        group = best_candidate == c_idx
        if not np.any(group):
            continue
        refit = batched_anchored_gp_deformation(
            a0[group], a1[group],
            kernel_length_scale=sigma, signal_variance=signal_variance,
            ridge=lam, condition_threshold=condition_threshold,
            prior_mean=prior_mean, kernel=family, jet_order=jet_order,
            weight_kernel=(
                full_weight_matrix[group]
                if full_weight_matrix is not None
                else weight_kernel
            ),
            bandwidth=bandwidth,
        )
        F[group] = refit["F"]
        if hessian is not None:
            hessian[group] = refit["hessian"]
        if third is not None:
            third[group] = refit["third"]
        residual[group] = refit["residual"]
        normalized_residual[group] = refit["normalized_residual"]
        length_scale[group] = refit["length_scale"]
        condition[group] = refit["condition"]
        valid[group] = refit["valid"]
        chosen_sigma[group] = sigma
        chosen_lambda[group] = lam
        chosen_kernel[group] = family

    out = {
        "F": F,
        "valid": valid,
        "residual": residual,
        "normalized_residual": normalized_residual,
        "length_scale": length_scale,
        "condition": condition,
        "neighbor_count": np.full(n, k),
        "holdout_score": np.where(np.isfinite(best_score), best_score, np.nan),
        "chosen_sigma": chosen_sigma,
        "chosen_lambda": chosen_lambda,
        "chosen_kernel": chosen_kernel,
        "prior_mean": prior_mean,
    }
    if hessian is not None:
        out["hessian"] = hessian
    if third is not None:
        out["third"] = third
    return out


def batched_bootstrap_polynomial(
    dx0: np.ndarray,
    dx1: np.ndarray,
    *,
    order: int,
    n_boot: int = 32,
    sample_fraction: float = 0.5,
    trim_keep: float = 0.25,
    oob_score: str = "median",
    seed: int | np.random.Generator = 0,
    ridge: float = 0.0,
    condition_threshold: float = 1.0e12,
    min_dof: int = 1,
    ci: tuple[float, float] = (2.5, 97.5),
) -> dict[str, np.ndarray]:
    """Out-of-bag-trimmed bootstrap of the local polynomial fit, batched.

    The plan's (section 8) bootstrap neighbourhood selection: draw ``n_boot``
    random sub-neighbourhoods without replacement, fit each, score each on its
    own out-of-bag neighbours, keep the best ``trim_keep`` fraction by that
    held-out residual, and aggregate the survivors with an elementwise median.
    Training residual is never used for selection -- OOB residual is the whole
    point, and it is what makes the estimator robust to a few noisy or
    misbehaving tracers in the pool.

    All ``n_centers x n_boot`` fits run as one batched solve.

    Two deliberate refinements over the plan's formulas, both forced by the
    corrupted-tracer use case this exists for:

    * ``sample_fraction`` defaults to 0.5, not 0.75. With ``c`` corrupted
      tracers in a pool of ``k``, the probability a bag of size ``m`` is clean
      is roughly ``((k-m)/k)^c``; at ``m = 0.75 k`` almost no bag is clean and
      trimming has nothing good to keep.
    * ``oob_score="median"`` scores each fit by the *median* out-of-bag
      per-neighbour residual norm rather than the plan's RMS. A corrupted
      out-of-bag neighbour inflates every fit's RMS score by the same large
      amount, which destroys the ranking exactly when it matters; the median
      ignores it. Pass ``"rms"`` to reproduce the plan's formula.

    Returns the aggregated ``F``, the spread and percentile CI of the kept
    samples (the local uncertainty the plan asks for), the median OOB residual
    of the kept samples (the quality signal), and bookkeeping counts.
    """

    if oob_score not in ("median", "rms"):
        raise ValueError(f"unknown oob_score: {oob_score!r}")

    a0 = np.asarray(dx0, dtype=float)
    a1 = np.asarray(dx1, dtype=float)
    if a0.shape != a1.shape or a0.ndim != 3:
        raise ValueError("dx0 and dx1 must both have shape (n_centers, k, dim)")
    n, k, dim = a0.shape
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    # Every bag is itself a local polynomial fit, so it needs more neighbours
    # than the library has terms. Without this the bags silently come back
    # all-NaN and the "bootstrap" degrades to an empty aggregation.
    n_terms = len(polynomial_terms(dim, order))
    min_bag = n_terms + max(0, int(min_dof))
    if min_bag > k - 1:
        raise ValueError(
            f"order-{order} bootstrap needs at least {min_bag + 1} neighbours "
            f"(library has {n_terms} terms, each bag needs {min_dof} residual "
            f"degree(s) of freedom, and at least one neighbour must stay "
            f"out-of-bag); got k={k}"
        )

    requested_m = int(round(sample_fraction * k))
    m = max(min(requested_m, k - 1), min_bag)
    n_oob = k - m

    # Random m-subsets without replacement, per centre per draw.
    perm = np.argsort(rng.random((n, n_boot, k)), axis=2)
    in_bag = perm[:, :, :m]                      # (n, n_boot, m)
    out_bag = perm[:, :, m:]                     # (n, n_boot, n_oob)

    take = lambda arr, idx: np.take_along_axis(
        arr[:, None, :, :].repeat(n_boot, axis=1), idx[..., None], axis=2
    )
    sub0 = take(a0, in_bag).reshape(n * n_boot, m, dim)
    sub1 = take(a1, in_bag).reshape(n * n_boot, m, dim)
    oob0 = take(a0, out_bag).reshape(n * n_boot, n_oob, dim)
    oob1 = take(a1, out_bag).reshape(n * n_boot, n_oob, dim)

    fit = batched_polynomial_deformation(
        sub0, sub1, order=order, ridge=ridge,
        condition_threshold=condition_threshold, min_dof=min_dof,
    )
    F_samples = fit["F"].reshape(n, n_boot, dim, dim)
    sample_valid = fit["valid"].reshape(n, n_boot)

    # Out-of-bag residual of each fitted local model (full polynomial, not
    # just its linear part).
    h = np.where(np.isfinite(fit["length_scale"]) & (fit["length_scale"] > 0),
                 fit["length_scale"], 1.0)
    exponents = np.asarray(polynomial_terms(dim, order), dtype=int)
    xi = oob0 / h[:, None, None]
    psi = np.prod(xi[:, :, None, :] ** exponents[None, None, :, :], axis=3)
    predicted = np.einsum("nqp,npd->nqd", psi, np.nan_to_num(fit["coefficients"]))
    point_norms = np.linalg.norm(oob1 - predicted, axis=2)
    if oob_score == "median":
        oob_res = np.median(point_norms, axis=1)
    else:
        oob_res = np.sqrt(np.mean(point_norms**2, axis=1))
    oob_res = np.where(fit["valid"], oob_res, np.inf).reshape(n, n_boot)

    n_keep = max(1, int(np.ceil(trim_keep * n_boot)))
    ranked = np.argsort(oob_res, axis=1)[:, :n_keep]          # best by OOB
    kept_F = np.take_along_axis(F_samples, ranked[:, :, None, None], axis=1)
    kept_res = np.take_along_axis(oob_res, ranked, axis=1)
    kept_valid = np.take_along_axis(sample_valid, ranked, axis=1)

    # A kept slot is only meaningful if that sample was valid; mask others.
    kept_F = np.where(kept_valid[:, :, None, None], kept_F, np.nan)
    kept_res = np.where(kept_valid, kept_res, np.nan)
    n_valid_kept = kept_valid.sum(axis=1)

    with np.errstate(invalid="ignore"):
        F = np.nanmedian(kept_F, axis=1)
        spread = np.nanstd(kept_F, axis=1)
        ci_low = np.nanpercentile(kept_F, ci[0], axis=1)
        ci_high = np.nanpercentile(kept_F, ci[1], axis=1)
        oob_residual = np.nanmedian(kept_res, axis=1)

    valid = (n_valid_kept >= 1) & np.all(np.isfinite(F.reshape(n, -1)), axis=1)
    F[~valid] = np.nan
    return {
        "F": F,
        "valid": valid,
        "oob_residual": np.where(valid, oob_residual, np.nan),
        "spread": spread,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_valid_samples": sample_valid.sum(axis=1),
        "n_kept": n_valid_kept,
        "subset_size": np.full(n, m),
        # The realized bag fraction, which is `sample_fraction` unless the
        # library forced a larger bag. Report it rather than let a caption
        # quote a fraction that was not used.
        "sample_fraction": float(m) / float(k),
        "requested_sample_fraction": float(sample_fraction),
    }




__all__ = [
    "evaluate_prior_mean",
    "GP_KERNEL_FAMILIES",
    "OPTIMIZED_GP_CANDIDATES",
    "batched_anchored_gp_deformation",
    "batched_bootstrap_polynomial",
    "batched_optimized_gp_deformation",
    "batched_polynomial_deformation",
    "polynomial_terms",
]
