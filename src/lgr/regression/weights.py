"""Neighbourhood weight kernels and PSD weight matrices for LGR.

Both math notes define the local regression with a weight matrix -- Paper 1
section 4 as ``||(X_t - B Psi) K^(1/2)||_F^2 + gamma ||B Gamma||_F^2`` -- but
the nonlinear estimators were unweighted, so ``K = I`` was baked in. That made
the paper's reduction claim ("standard LGR is recovered at ``p = 1``") true
only against an *unweighted* first-order baseline, and made bandwidth
sensitivity -- which section 10 lists as a required metric -- unreportable for
any nonlinear model.

This module supplies the weights, in the estimators' **scaled** coordinates
``xi = z / h``. Working in scaled coordinates is what makes ``bandwidth``
dimensionless and portable: ``bandwidth=1`` is one RMS neighbourhood radius on
every flow and at every scale, so the same number means the same thing in the
double gyre, the Bickley jet and an ocean dataset.

Uniform weighting is the default everywhere. It is exactly what the estimators
did before, so every existing result reproduces bit-for-bit and weighting is a
deliberate, reportable choice rather than a silent change of baseline.
"""

from __future__ import annotations

import math
from typing import Callable, Mapping

import numpy as np

#: Weight kernels available by name. Each maps ``u = |xi| / bandwidth`` to a
#: weight. Names match the standalone first-order kernels in this subpackage,
#: and -- as there -- the weight *is* the named kernel, not its square.
WEIGHT_KERNELS: tuple[str, ...] = (
    "uniform",
    "gaussian",
    "epanechnikov",
    "tricube",
)


# ``np.ndarray`` covers both the long-standing per-neighbour weight vector
# and a full positive-semidefinite matrix.  Keeping the two under one public
# setting is useful: a diagonal matrix is precisely the old vector case.
WeightSpec = str | np.ndarray | Callable[[np.ndarray], np.ndarray] | None


def _uniform(u: np.ndarray) -> np.ndarray:
    return np.ones_like(u)


def _gaussian(u: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * u**2)


def _epanechnikov(u: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, 1.0 - u**2)


def _tricube(u: np.ndarray) -> np.ndarray:
    return np.where(u < 1.0, np.maximum(0.0, 1.0 - u**3) ** 3, 0.0)


_PROFILES: Mapping[str, Callable[[np.ndarray], np.ndarray]] = {
    "uniform": _uniform,
    "gaussian": _gaussian,
    "epanechnikov": _epanechnikov,
    "tricube": _tricube,
}


def neighbourhood_weights(
    xi: np.ndarray,
    kernel: WeightSpec = None,
    *,
    bandwidth: float = 1.0,
) -> np.ndarray:
    """Per-neighbour weights for scaled local coordinates ``xi``.

    Parameters
    ----------
    xi
        Scaled neighbour coordinates, shape ``(..., n_neighbours, dim)``.
    kernel
        ``None`` or ``"uniform"`` for unweighted (the default everywhere);
        one of :data:`WEIGHT_KERNELS`; a callable mapping ``u`` to weights;
        or a precomputed weight array broadcastable to ``xi.shape[:-1]``.
        For a full PSD matrix, use :func:`neighbourhood_weight_matrix`.
    bandwidth
        Kernel bandwidth in units of the neighbourhood length scale ``h``,
        so it is dimensionless. Must be positive.

    Returns
    -------
    np.ndarray
        Non-negative weights shaped ``xi.shape[:-1]``.

    Notes
    -----
    Compact-support kernels can zero every neighbour if ``bandwidth`` is set
    far below the cloud radius. That is a real, reportable failure of the
    configuration rather than something to paper over, so the weights are
    returned as-is; callers gate on the resulting rank and effective sample
    size, which is where such a neighbourhood should be rejected.
    """

    points = np.asarray(xi, dtype=float)
    if points.ndim < 2:
        raise ValueError("xi must have shape (..., n_neighbours, dim)")

    if kernel is None:
        return np.ones(points.shape[:-1], dtype=float)
    if isinstance(kernel, np.ndarray):
        weights = np.asarray(kernel, dtype=float)
        if weights.shape != points.shape[:-1]:
            weights = np.broadcast_to(weights, points.shape[:-1])
        if np.any(weights < 0.0):
            raise ValueError("precomputed weights must be non-negative")
        return np.array(weights, dtype=float)

    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("bandwidth must be a positive, finite number")

    u = np.linalg.norm(points, axis=-1) / float(bandwidth)
    if callable(kernel):
        weights = np.asarray(kernel(u), dtype=float)
        if weights.shape != u.shape:
            raise ValueError("weight callable returned an unexpected shape")
        return weights

    name = str(kernel).lower()
    if name not in _PROFILES:
        raise ValueError(
            f"unknown weight kernel: {kernel!r}; expected one of {WEIGHT_KERNELS}"
        )
    return _PROFILES[name](u)


def neighbourhood_weight_matrix(
    xi: np.ndarray,
    kernel: WeightSpec = None,
    *,
    bandwidth: float = 1.0,
) -> np.ndarray:
    r"""Return a PSD neighbour-weight matrix for each local cloud.

    Named kernels, callables that return one value per neighbour, and
    precomputed vectors retain their established interpretation:

    .. math:: W = \operatorname{diag}(w_1, \ldots, w_K).

    A precomputed square array is instead interpreted as the full matrix
    :math:`W`.  It may have shape ``(K, K)`` for one cloud, or be broadcastable
    to ``(..., K, K)`` for batched clouds.  The matrix must be finite,
    symmetric, and positive semidefinite.  Thus correlated or contrast-like
    observations are supported without pretending that they have independent
    per-neighbour weights.

    For a batched cloud whose batch size happens to equal ``K``, an array of
    shape ``(K, K)`` is necessarily ambiguous with one precomputed vector per
    batch member.  Preserve the latter legacy interpretation; pass a shared
    matrix as ``W[None, :, :]`` in that rare case.
    """

    points = np.asarray(xi, dtype=float)
    if points.ndim < 2:
        raise ValueError("xi must have shape (..., n_neighbours, dim)")
    k = points.shape[-2]
    if k < 1:
        raise ValueError("at least one neighbour is required")

    vector_shape = points.shape[:-1]
    matrix_shape = (*vector_shape, k)

    def diagonal(values: np.ndarray) -> np.ndarray:
        vector = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(vector)) or np.any(vector < 0.0):
            raise ValueError("per-neighbour weights must be finite and non-negative")
        return vector[..., :, None] * np.eye(k, dtype=float)

    # An array or callable can deliberately supply a full W.  Try the vector
    # contract first so every existing precomputed-vector call keeps its exact
    # meaning, including a batched vector whose leading size equals K.
    if isinstance(kernel, np.ndarray) or callable(kernel) and not isinstance(kernel, str):
        if isinstance(kernel, np.ndarray):
            values = np.asarray(kernel, dtype=float)
        else:
            if not np.isfinite(bandwidth) or bandwidth <= 0.0:
                raise ValueError("bandwidth must be a positive, finite number")
            u = np.linalg.norm(points, axis=-1) / float(bandwidth)
            values = np.asarray(kernel(u), dtype=float)

        try:
            vector = np.broadcast_to(values, vector_shape)
        except ValueError:
            vector = None
        if vector is not None:
            return diagonal(vector)

        try:
            matrix = np.broadcast_to(values, matrix_shape)
        except ValueError as exc:
            raise ValueError(
                "precomputed weights must be broadcastable to either "
                f"{vector_shape} or {matrix_shape}"
            ) from exc
        return validate_psd_weight_matrix(matrix)

    return diagonal(neighbourhood_weights(points, kernel, bandwidth=bandwidth))


def validate_psd_weight_matrix(matrix: np.ndarray) -> np.ndarray:
    """Validate and symmetrize finite positive-semidefinite matrices.

    Tiny negative eigenvalues caused by roundoff are clipped to zero.  A
    materially asymmetric or indefinite matrix is rejected rather than
    silently changing the regression objective.
    """

    weights = np.asarray(matrix, dtype=float)
    if weights.ndim < 2 or weights.shape[-1] != weights.shape[-2]:
        raise ValueError("weight matrix must have shape (..., n_neighbours, n_neighbours)")
    if not np.all(np.isfinite(weights)):
        raise ValueError("weight matrix must be finite")

    k = weights.shape[-1]
    if k < 1:
        raise ValueError("weight matrix must have at least one neighbour")
    transpose = np.swapaxes(weights, -1, -2)
    symmetric = 0.5 * (weights + transpose)
    scale = np.maximum(np.max(np.abs(symmetric), axis=(-2, -1)), 1.0)
    tolerance = 128.0 * np.finfo(float).eps * float(k) * scale
    asymmetry = np.max(np.abs(weights - transpose), axis=(-2, -1))
    if np.any(asymmetry > tolerance):
        raise ValueError("weight matrix must be symmetric")

    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    if np.any(eigenvalues < -tolerance[..., None]):
        raise ValueError("weight matrix must be positive semidefinite")

    # Avoid perturbing ordinary diagonal/kernel weights.  Reconstruct only
    # batches that need the roundoff repair.
    repair = np.any(eigenvalues < 0.0, axis=-1)
    if np.any(repair):
        # Reassemble W itself, V diag(max(lambda, 0)) V^T -- not its square
        # root, which is what :func:`psd_matrix_sqrt` is for.
        repaired = (eigenvectors * np.maximum(eigenvalues, 0.0)[..., None, :]) \
            @ np.swapaxes(eigenvectors, -1, -2)
        symmetric = np.where(repair[..., None, None], repaired, symmetric)
    return symmetric


def psd_matrix_sqrt(matrix: np.ndarray, *, validate: bool = True) -> np.ndarray:
    r"""Symmetric square root :math:`W^{1/2}` of a PSD weight matrix."""

    weights = validate_psd_weight_matrix(matrix) if validate else np.asarray(matrix, dtype=float)
    eigenvalues, eigenvectors = np.linalg.eigh(weights)
    if validate:
        eigenvalues = np.maximum(eigenvalues, 0.0)
    return (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))[..., None, :]) \
        @ np.swapaxes(eigenvectors, -1, -2)


def weight_matrix_effective_sample_size(matrix: np.ndarray) -> np.ndarray:
    r"""Spectral effective sample size of a PSD weight matrix.

    This is the participation ratio

    .. math:: n_\mathrm{eff} = \frac{\operatorname{tr}(W)^2}
       {\operatorname{tr}(W^2)},

    which is Kish's usual effective sample size when ``W`` is diagonal.
    """

    weights = np.asarray(matrix, dtype=float)
    if weights.ndim < 2 or weights.shape[-1] != weights.shape[-2]:
        raise ValueError("weight matrix must be square")
    total = np.trace(weights, axis1=-2, axis2=-1)
    square = np.einsum("...ij,...ji->...", weights, weights)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(square > 0.0, total**2 / np.maximum(square, 1e-300), 0.0)


def weighted_residual_rms(residual_vectors: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    r"""Return :math:`\sqrt{\operatorname{tr}(R^\top W R)/\operatorname{tr}(W)}`.

    ``residual_vectors`` has shape ``(..., K, dim)`` and ``matrix`` has shape
    ``(..., K, K)``.  The result is scalar per leading batch index.
    """

    residuals = np.asarray(residual_vectors, dtype=float)
    weights = np.asarray(matrix, dtype=float)
    if residuals.ndim < 2 or weights.ndim < 2:
        raise ValueError("residual vectors and weight matrix need neighbour axes")
    if residuals.shape[-2] != weights.shape[-1] or weights.shape[-1] != weights.shape[-2]:
        raise ValueError("residual vectors and weight matrix have incompatible shapes")
    numerator = np.einsum("...id,...ij,...jd->...", residuals, weights, residuals)
    total = np.trace(weights, axis1=-2, axis2=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        value = np.sqrt(np.maximum(numerator, 0.0) / np.maximum(total, 1e-300))
    return np.where(total > 0.0, value, np.nan)


def effective_sample_size(weights: np.ndarray, axis: int = -1) -> np.ndarray:
    r"""Kish effective sample size :math:`(\sum w)^2 / \sum w^2`.

    This is the count that belongs in the residual degrees-of-freedom
    correction once weights are in play: a neighbourhood of 40 tracers whose
    weights decay to nothing beyond the nearest 8 is, for the purposes of
    fitting, an 8-tracer neighbourhood. Reduces to the plain count for
    uniform weights.
    """

    w = np.asarray(weights, dtype=float)
    total = np.sum(w, axis=axis)
    square = np.sum(w * w, axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(square > 0.0, total**2 / np.maximum(square, 1e-300), 0.0)


def degree_penalty(
    terms: tuple[tuple[int, ...], ...],
    growth: float = 1.0,
) -> np.ndarray:
    r"""Diagonal Tikhonov matrix :math:`\Gamma` for the monomial library.

    The penalty metric of the manuscript, :math:`N = \Gamma^2 =
    \operatorname{diag}(\alpha!\,g^{2(|\alpha|-1)})`: the entry
    :math:`\alpha!` on the monomial :math:`\xi^\alpha` makes
    :math:`\operatorname{tr}(B N B^\top)` a sum of squared components of the
    estimated tensor, order by order, which a rotation of the neighbourhood
    leaves unchanged (a plain identity counts each mixed monomial once where
    the tensor counts it by multiplicity, and is not invariant). The optional
    ``growth`` grades the orders on top of that: in scaled coordinates every
    monomial is :math:`O(1)`, so shrinking the high-order block harder is a
    genuine modelling choice, not a rescaling.

    ``Gamma_ll = sqrt(alpha_l!) * growth^(|alpha_l| - 1)``; the linear block
    has :math:`\alpha! = 1`, so at ``growth = 1`` the deformation gradient
    itself is penalized exactly as a plain ridge would.
    """

    if not np.isfinite(growth) or growth <= 0.0:
        raise ValueError("growth must be a positive, finite number")
    degrees = np.array([max(1, int(sum(term))) for term in terms], dtype=float)
    factorials = np.array(
        [np.prod([math.factorial(int(a)) for a in term]) for term in terms],
        dtype=float,
    )
    return np.asarray(
        np.sqrt(factorials) * float(growth) ** (degrees - 1.0), dtype=float
    )


__all__ = [
    "WEIGHT_KERNELS",
    "WeightSpec",
    "degree_penalty",
    "effective_sample_size",
    "neighbourhood_weight_matrix",
    "neighbourhood_weights",
    "psd_matrix_sqrt",
    "validate_psd_weight_matrix",
    "weight_matrix_effective_sample_size",
    "weighted_residual_rms",
]
