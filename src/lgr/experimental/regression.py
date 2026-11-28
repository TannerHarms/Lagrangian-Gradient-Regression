"""Experimental library-based deformation regression."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable, Mapping, Protocol

import numpy as np

from lgr.array_api import (
    DeformationResult,
    ErrorResult,
    NeighborResult,
    TrajectoryData,
    _select_time_indices,
    as_trajectory_data,
    build_knn_neighbors,
)
from lgr.regression.batched import (
    _POLYNOMIAL_PRIOR_ORDER,
    PRIOR_MEANS,
    batched_polynomial_deformation,
    polynomial_terms,
)
from lgr.regression.weights import (
    WeightSpec,
    degree_penalty,
    neighbourhood_weight_matrix,
    psd_matrix_sqrt,
    weight_matrix_effective_sample_size,
    weighted_residual_rms,
)


def _weight_label(kernel: Any) -> str:
    """Short, serializable description of a weight-kernel setting."""

    if kernel is None:
        return "uniform"
    if isinstance(kernel, np.ndarray):
        is_square = kernel.ndim >= 2 and kernel.shape[-1] == kernel.shape[-2]
        return "precomputed_matrix" if is_square else "precomputed"
    if callable(kernel) and not isinstance(kernel, str):
        return getattr(kernel, "__name__", "callable")
    return str(kernel)


class LocalBasis(Protocol):
    """Protocol for local library bases evaluated at scaled coordinates."""

    @property
    def name(self) -> str:
        """Short basis identifier."""
        ...

    @property
    def terms(self) -> tuple[tuple[int, ...], ...]:
        """Deterministic term descriptors."""
        ...

    def evaluate(self, xi: np.ndarray) -> np.ndarray:
        """Evaluate basis terms at points shaped ``(n_samples, dim)``."""
        ...

    def derivative(self, order: int) -> np.ndarray:
        """Return basis derivatives at zero.

        The returned array has shape ``(dim,) * order + (n_terms,)`` for
        ``order >= 1``. Values are derivatives with respect to scaled local
        coordinates.
        """
        ...


@dataclass(frozen=True)
class PolynomialBasis:
    """Degree-ascending monomial basis for local coordinates."""

    order: int
    dim: int
    include_intercept: bool = False
    _terms: tuple[tuple[int, ...], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.order < 0:
            raise ValueError("order must be non-negative")
        if self.dim < 1:
            raise ValueError("dim must be at least 1")

        terms: list[tuple[int, ...]] = []
        if self.include_intercept:
            terms.append(tuple(0 for _ in range(self.dim)))
        for degree in range(1, self.order + 1):
            terms.extend(_terms_of_degree(self.dim, degree))
        object.__setattr__(self, "_terms", tuple(terms))

    @property
    def name(self) -> str:
        suffix = "with_intercept" if self.include_intercept else "no_intercept"
        return f"polynomial_order_{self.order}_{suffix}"

    @property
    def terms(self) -> tuple[tuple[int, ...], ...]:
        return self._terms

    def evaluate(self, xi: np.ndarray) -> np.ndarray:
        points = np.asarray(xi, dtype=float)
        if points.ndim == 1:
            points = points[None, :]
        if points.ndim != 2 or points.shape[1] != self.dim:
            raise ValueError("xi must have shape (n_samples, dim)")

        if len(self.terms) == 0:
            return np.empty((points.shape[0], 0), dtype=float)

        columns = [
            np.prod(points ** np.asarray(term, dtype=int)[None, :], axis=1)
            for term in self.terms
        ]
        return np.column_stack(columns)

    def derivative(self, order: int) -> np.ndarray:
        if order < 0:
            raise ValueError("derivative order must be non-negative")
        if order == 0:
            values = np.zeros(len(self.terms), dtype=float)
            zero = tuple(0 for _ in range(self.dim))
            for term_idx, term in enumerate(self.terms):
                if term == zero:
                    values[term_idx] = 1.0
            return values

        shape = (self.dim,) * order + (len(self.terms),)
        deriv = np.zeros(shape, dtype=float)
        for axes in product(range(self.dim), repeat=order):
            beta = [0] * self.dim
            for axis in axes:
                beta[axis] += 1
            beta_tuple = tuple(beta)
            factor = float(math.prod(math.factorial(value) for value in beta))
            for term_idx, term in enumerate(self.terms):
                if term == beta_tuple:
                    deriv[(*axes, term_idx)] = factor
        return deriv


@dataclass(frozen=True)
class LocalLibraryDeformationResult:
    """Result from one local library deformation fit."""

    basis_name: str
    coefficients: np.ndarray
    F: np.ndarray | None
    hessian: np.ndarray | None
    valid: bool
    basis_terms: tuple[tuple[int, ...], ...]
    rms_residual: float | None
    normalized_residual: float | None
    condition_number: float
    length_scale: float
    residual_vectors: np.ndarray | None = None
    prediction_variance: np.ndarray | None = None
    F_variance: np.ndarray | None = None
    hessian_variance: np.ndarray | None = None
    order: int | None = None
    effective_dof: float | None = None
    neighbor_count: float | None = None
    """Effective (Kish) neighbour count, which equals the raw count when the
    weighting is uniform. It is the count the residual dof correction needs:
    a narrow bandwidth can leave 40 tracers contributing like 8."""

    F_covariance: np.ndarray | None = None
    """Covariance of one *row* of ``F``, shape ``(dim, dim)``.

    Output components share the design and have independent noise, so the
    full covariance is ``I_d (x) F_covariance``; see
    :meth:`vec_F_covariance`. ``F_variance`` is its diagonal.
    """

    basis: LocalBasis | None = None
    """The library this fit used, kept so the result can evaluate itself."""

    local_coordinates: np.ndarray | None = None
    """Raw neighbour displacements ``(dim, n_neighbours)`` the fit saw.

    A kernel method's prediction depends on where its training points were,
    so the GP cannot be evaluated at new points without them.
    """

    metadata: Mapping[str, Any] = field(default_factory=dict)

    def predict(self, z: np.ndarray) -> np.ndarray:
        r"""Evaluate the fitted local relative flow map at displacements ``z``.

        ``z`` has shape ``(n_points, dim)`` in **raw** (unscaled) local
        coordinates -- the same units as the ``X0`` the fit was given -- and
        the return has shape ``(n_points, dim)``.

        This exists because every caller that needed it was writing its own
        copy: three figure modules and the model selector each re-derived
        :math:`\psi(z/h)\hat{B}^\top` or the anchored cross-kernel by hand,
        with their own conventions for the length scale and the prior mean.
        A fitted model should know how to evaluate itself.

        Raises
        ------
        ValueError
            If the fit is invalid, or if the result was built without the
            information needed to evaluate it.
        """

        if not self.valid:
            raise ValueError(
                "cannot predict from an invalid fit "
                f"({self.metadata.get('reason', 'unknown reason')})"
            )
        points = np.atleast_2d(np.asarray(z, dtype=float))
        h = float(self.length_scale)
        if not np.isfinite(h) or h <= np.finfo(float).eps:
            raise ValueError("fit has a degenerate length scale")
        xi = points / h

        if self.metadata.get("anchored", False):
            if self.local_coordinates is None:
                raise ValueError(
                    "anchored-GP prediction needs the training coordinates; "
                    "this result was built without them"
                )
            centers = np.asarray(self.local_coordinates, dtype=float).T / h
            cross = _anchored_rbf_kernel(
                xi,
                centers,
                kernel_length_scale=float(self.metadata["kernel_length_scale"]),
                signal_variance=float(self.metadata["signal_variance"]),
            )
            predicted = cross @ np.asarray(self.coefficients, dtype=float).T
            # The posterior mean is the prior mean plus the kernel sum.
            prior_mean = self.metadata.get("prior_mean", "linear")
            if prior_mean == "identity":
                predicted = predicted + points
            elif prior_mean in _POLYNOMIAL_PRIOR_ORDER:
                basis = PolynomialBasis(
                    order=int(self.metadata["prior_order"]), dim=points.shape[1]
                )
                prior_coefficients = np.asarray(
                    self.metadata["prior_coefficients"], dtype=float
                )
                predicted = predicted + basis.evaluate(xi) @ prior_coefficients.T
            return predicted

        if self.basis is None:
            raise ValueError(
                "library prediction needs the basis; this result was built "
                "without it"
            )
        psi = self.basis.evaluate(xi)
        return psi @ np.asarray(self.coefficients, dtype=float).T

    @property
    def jacobian(self) -> np.ndarray | None:
        """Compatibility alias for the first derivative."""

        return self.F

    @property
    def residual(self) -> float | None:
        """Compatibility alias for scalar RMS residual."""

        return self.rms_residual

    @property
    def dof_scale(self) -> float:
        r"""Small-sample inflation factor :math:`\sqrt{K/(K-\nu)}`.

        ``rms_residual`` divides by the neighbour count *K*, so it is the
        *biased* residual: a fit with as many parameters as neighbours
        interpolates and reports exactly zero however wrong its gradient is.
        Dividing by the residual degrees of freedom :math:`K-\nu` instead
        removes that bias, which is what makes residuals comparable between
        models of different capacity -- a degree-4 library carries 14 terms in
        2D against a linear model's 2, so without the correction the richer
        model wins on residual for free.

        Returns ``nan`` when there are no residual degrees of freedom.
        """

        if self.effective_dof is None or self.neighbor_count is None:
            return 1.0
        dof = float(self.neighbor_count) - float(self.effective_dof)
        if not np.isfinite(dof) or dof <= 0.0:
            return math.nan
        return math.sqrt(float(self.neighbor_count) / dof)

    @property
    def dof_residual(self) -> float | None:
        """RMS residual corrected for the parameters the fit consumed."""

        if self.rms_residual is None:
            return None
        return float(self.rms_residual) * self.dof_scale

    def vec_F_covariance(self) -> np.ndarray | None:
        r"""Full ``Cov(vec(F))`` with ``vec`` stacking the **rows** of ``F``.

        This is the ordering
        :func:`lgr.metrics.uncertainty.ftle_uncertainty` expects, so a fitted
        local model can propagate its own gradient uncertainty through to
        sigma_FTLE without the caller reassembling anything.
        """

        if self.F_covariance is None:
            return None
        dim = self.F_covariance.shape[0]
        return np.kron(np.eye(dim), np.asarray(self.F_covariance, dtype=float))

    @property
    def curvature_scale(self) -> float | None:
        r"""Predicted first-order bias of *this* neighbourhood, from the Hessian.

        The estimated Hessian is currently computed and then discarded, but it
        answers a question nothing else in the pipeline can: *how much would a
        linear model have been wrong here?* Truncating the Taylor expansion at
        first order leaves :math:`\tfrac12 H[z,z]`, so over a neighbourhood of
        radius :math:`h` the discarded term is of size

        .. math:: \tfrac12 \|H\|\,h^2 .

        That is a **predicted** bias, derived from the fitted model, and it is
        independent of the residual, which is a *measured* misfit. The two
        disagreeing is informative: a small residual with a large predicted
        curvature means the neighbourhood is too small to see the curvature it
        contains; a large residual with small predicted curvature points at
        noise or tracer heterogeneity rather than unresolved deformation.

        ``None`` when the library has no Hessian (degree 1).
        """

        if self.hessian is None or not self.valid:
            return None
        norm = float(np.linalg.norm(np.asarray(self.hessian, dtype=float)))
        return 0.5 * norm * float(self.length_scale) ** 2

    @property
    def curvature_ratio(self) -> float | None:
        """Predicted linear-model bias relative to the observed displacement.

        Dimensionless, and directly comparable with
        :attr:`normalized_residual`: both are fractions of the initial
        neighbourhood radius, so plotting one against the other separates
        "unresolved curvature" from "noise" on a single axis.
        """

        scale = self.curvature_scale
        if scale is None or self.rms_residual is None:
            return None
        h = float(self.length_scale)
        if not np.isfinite(h) or h <= 0.0:
            return None
        return scale / h

    @property
    def normalized_dof_residual(self) -> float | None:
        """Dimensionless residual corrected for fitted degrees of freedom."""

        if self.normalized_residual is None:
            return None
        return float(self.normalized_residual) * self.dof_scale


PolynomialDeformationResult = LocalLibraryDeformationResult


@dataclass
class LibraryDeformationRegression:
    """Fit one local neighborhood with a generic basis library."""

    basis: LocalBasis
    regularization: float | None = 0.0
    length_scale: str | float = "rms"
    condition_threshold: float = 1.0e12
    weights: WeightSpec = None
    """Neighbourhood weight kernel, evaluated in scaled coordinates.

    ``None`` (the default) is uniform weighting, which is exactly what this
    class did before weights existed, so existing results reproduce
    bit-for-bit. Pass a name from
    :data:`lgr.regression.weights.WEIGHT_KERNELS` -- or a callable, a
    precomputed weight vector, or a finite symmetric PSD matrix -- to solve
    the weighted problem,

    ``argmin_B ||W^(1/2) (X_t - B Psi)||_F^2 + gamma ||B Gamma||_F^2``.

    A vector means ``W = diag(w)`` and is fully backward compatible.  A full
    matrix preserves cross-neighbour terms in both the normal equations and
    the reported residual.

    Weighting matters for more than fidelity to the notes: standard LGR is
    kernel-weighted, so an unweighted first-order row is not the published
    baseline, and bandwidth sensitivity cannot be reported at all without it.
    """

    bandwidth: float = 1.0
    """Weight-kernel bandwidth in units of the neighbourhood length scale.

    Dimensionless by construction, because the weights are evaluated on
    ``xi = z / h``: ``bandwidth = 1`` means one RMS neighbourhood radius on
    every flow and at every scale. Ignored for uniform weighting.
    """

    penalty_growth: float = 1.0
    """Per-degree multiplier for the Tikhonov matrix ``Gamma``.

    ``Gamma_ll = penalty_growth^(deg - 1)``, so higher-order blocks are
    shrunk harder than the linear block that carries the deformation
    gradient -- the graded penalty framework section 12 asks for. The default
    ``1.0`` is the identity, i.e. plain ridge.
    """

    min_dof: int = 1
    """Residual degrees of freedom required before a fit counts as valid.

    A neighbourhood with exactly as many neighbours as library terms is
    interpolated exactly, so its residual is identically zero no matter how
    wrong the extracted gradient is. Measured on a smooth non-polynomial map
    with a degree-2 library (``P = 5``): at ``K = 5`` the residual is
    ``4e-16`` while the true relative gradient error is ``5e-4`` -- *worse*
    than the same library at ``K = 30``. Since the residual is the paper's
    model-selection and reliability signal, a fit that cannot produce one is
    not a usable fit. ``min_dof = 1`` therefore requires ``K > P``. Set it to
    ``0`` to restore the older ``K >= P`` behaviour.
    """

    @property
    def name(self) -> str:
        return f"library_{self.basis.name}"

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> LocalLibraryDeformationResult:
        x0 = np.asarray(X0, dtype=float)
        x1 = np.asarray(X1, dtype=float)
        if x0.ndim != 2 or x1.ndim != 2 or x0.shape != x1.shape:
            raise ValueError("X0 and X1 must have matching shape (dim, n_neighbors)")

        dim, n_neighbors = x0.shape
        terms = tuple(self.basis.terms)
        n_terms = len(terms)
        coeff_nan = np.full((dim, n_terms), np.nan, dtype=float)
        F_nan = np.full((dim, dim), np.nan, dtype=float)
        hessian_nan = (
            np.full((dim, dim, dim), np.nan, dtype=float)
            if _basis_has_second_derivative(self.basis)
            else None
        )

        if n_terms == 0:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "empty_basis",
                math.nan,
                math.nan,
            )
        if n_neighbors < n_terms + max(0, int(self.min_dof)):
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "insufficient_neighbors",
                math.nan,
                math.nan,
                neighbor_count=n_neighbors,
                effective_dof=float(n_terms),
            )
        if not (np.all(np.isfinite(x0)) and np.all(np.isfinite(x1))):
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "non_finite_inputs",
                math.nan,
                math.nan,
            )

        h = _compute_length_scale(x0, self.length_scale)
        if not np.isfinite(h) or h <= np.finfo(float).eps:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "degenerate_length_scale",
                math.nan,
                h,
            )

        whitening = None
        if self.length_scale == "whiten":
            whitening = _whitening_transform(x0)
            if whitening is None:
                return self._invalid(
                    coeff_nan,
                    F_nan,
                    hessian_nan,
                    "degenerate_whitening",
                    math.nan,
                    h,
                    neighbor_count=float(n_neighbors),
                    effective_dof=float(n_terms),
                )
        scaled = x0 if whitening is None else whitening @ x0

        psi = self.basis.evaluate(scaled.T / h)
        if psi.shape != (n_neighbors, n_terms):
            raise ValueError("basis.evaluate returned an unexpected shape")
        if not np.all(np.isfinite(psi)):
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "non_finite_design",
                math.nan,
                h,
            )

        regularization = float(self.regularization or 0.0)
        weight_matrix = neighbourhood_weight_matrix(
            scaled.T / h, self.weights, bandwidth=self.bandwidth
        )
        weight_total = float(np.trace(weight_matrix))
        if not np.isfinite(weight_total) or weight_total <= 0.0:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "degenerate_weights",
                math.nan,
                h,
                neighbor_count=0.0,
                effective_dof=float(n_terms),
            )
        # The spectral participation ratio reduces to Kish's effective sample
        # size for diagonal weights.  For a full PSD W it measures how many
        # independently weighted observation directions remain.
        n_effective = float(weight_matrix_effective_sample_size(weight_matrix))
        penalty = degree_penalty(terms, self.penalty_growth)

        weight_sqrt = psd_matrix_sqrt(weight_matrix, validate=False)
        weighted_design = weight_sqrt @ psi
        design_rank = int(np.linalg.matrix_rank(weighted_design))

        # Judge rank and conditioning on the system that is actually solved.
        # `_solve_weighted_ridge` augments the design with sqrt(gamma) * Gamma,
        # so gating on the unregularized design makes a positive
        # `regularization` unable to rescue a rank-deficient or
        # ill-conditioned neighbourhood -- which is exactly what the Tikhonov
        # penalty is for.
        # The manuscript's penalty is gamma * n * tr(B N B^T): scaled by the
        # neighbour count so that gamma is independent of it.
        solved_design = (
            np.vstack([
                weighted_design,
                math.sqrt(regularization * n_neighbors) * np.diag(penalty),
            ])
            if regularization > 0.0
            else weighted_design
        )
        rank = int(np.linalg.matrix_rank(solved_design))
        condition = (
            float(np.linalg.cond(solved_design)) if rank == n_terms else math.inf
        )
        if rank < n_terms:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "rank_deficient_design",
                condition,
                h,
                rank=design_rank,
                neighbor_count=n_effective,
                effective_dof=float(n_terms),
            )
        if not np.isfinite(condition) or condition > self.condition_threshold:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "ill_conditioned_design",
                condition,
                h,
                rank=design_rank,
                neighbor_count=n_effective,
                effective_dof=float(n_terms),
            )

        if n_effective < n_terms + max(0, int(self.min_dof)):
            # Uniform weights make this identical to the raw-count gate above;
            # it only bites when a narrow bandwidth has effectively thrown
            # neighbours away, which is precisely when the raw count lies.
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "insufficient_effective_neighbors",
                math.nan,
                h,
                rank=design_rank,
                # The *effective* count, matching what a valid fit reports.
                # Recording the raw count here made `neighbor_count` mean two
                # different things depending on whether the fit succeeded.
                neighbor_count=n_effective,
                effective_dof=float(n_terms),
            )

        target = weight_sqrt @ x1.T
        try:
            coeff_t = _solve_weighted_ridge(
                weighted_design,
                target,
                regularization * n_neighbors,
                penalty,
            )
        except np.linalg.LinAlgError:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "solve_failed",
                condition,
                h,
                rank=design_rank,
                neighbor_count=n_effective,
                effective_dof=float(n_terms),
            )
        coeff = coeff_t.T

        F = _extract_first_derivative(coeff, self.basis, h, dim)
        hessian = (
            _extract_second_derivative(coeff, self.basis, h, dim)
            if _basis_has_second_derivative(self.basis)
            else None
        )
        if whitening is not None:
            # The fit is in whitened coordinates u = W z, so the chain rule
            # carries every input index back: dq/dz = (dq/du) W, and the
            # Hessian contracts W on both of its input indices.
            F = F @ whitening
            if hessian is not None:
                hessian = np.einsum("mcd,ca,db->mab", hessian, whitening, whitening)
        predicted = psi @ coeff.T
        residual_vectors = x1.T - predicted
        if not (
            np.all(np.isfinite(coeff))
            and np.all(np.isfinite(F))
            and (hessian is None or np.all(np.isfinite(hessian)))
            and np.all(np.isfinite(residual_vectors))
        ):
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "non_finite_outputs",
                condition,
                h,
                rank=design_rank,
                neighbor_count=n_effective,
                effective_dof=float(n_terms),
            )

        # rho = sqrt(tr(R^T W R) / tr(W)); this is the old weighted RMS when
        # W is diagonal, and preserves correlated residual directions for a
        # general PSD matrix.  rho-tilde = rho / h uses the initial RMS cloud
        # radius, so local stretching never changes the diagnostic's scale.
        rms = float(weighted_residual_rms(residual_vectors, weight_matrix))
        normalized = rms / h

        F_variance, hessian_variance, F_covariance = _library_derivative_variance(
            psi,
            weight_matrix,
            residual_vectors,
            self.basis,
            h,
            dim,
            n_effective,
            n_terms,
            regularization,
            penalty,
            want_hessian=hessian is not None,
        )

        return LocalLibraryDeformationResult(
            basis_name=self.basis.name,
            coefficients=coeff,
            F=F,
            hessian=hessian,
            valid=True,
            basis_terms=terms,
            rms_residual=rms,
            normalized_residual=float(normalized),
            condition_number=condition,
            length_scale=float(h),
            residual_vectors=residual_vectors,
            F_variance=F_variance,
            F_covariance=F_covariance,
            hessian_variance=hessian_variance,
            order=getattr(self.basis, "order", None),
            effective_dof=float(n_terms),
            neighbor_count=n_effective,
            basis=self.basis,
            local_coordinates=x0,
            metadata={
                "rank": design_rank,
                "neighbor_count": n_neighbors,
                "effective_sample_size": n_effective,
                "regularization": regularization,
                "length_scale_mode": self.length_scale,
                "weights": _weight_label(self.weights),
                "bandwidth": float(self.bandwidth),
                "penalty_growth": float(self.penalty_growth),
                "condition_number_includes_regularization": regularization > 0.0,
                "effective_dof": float(n_terms),
                "residual_dof": n_effective - n_terms,
            },
        )

    def _invalid(
        self,
        coefficients: np.ndarray,
        F: np.ndarray,
        hessian: np.ndarray | None,
        reason: str,
        condition_number: float,
        length_scale: float,
        *,
        rank: int | None = None,
        neighbor_count: float | None = None,
        effective_dof: float | None = None,
    ) -> LocalLibraryDeformationResult:
        metadata: dict[str, Any] = {
            "reason": reason,
            "regularization": float(self.regularization or 0.0),
            "length_scale_mode": self.length_scale,
            "weights": _weight_label(self.weights),
            "bandwidth": float(self.bandwidth),
            "penalty_growth": float(self.penalty_growth),
            "min_dof": int(self.min_dof),
        }
        if rank is not None:
            metadata["rank"] = rank
        if neighbor_count is not None:
            metadata["neighbor_count"] = neighbor_count
        return LocalLibraryDeformationResult(
            basis_name=self.basis.name,
            coefficients=coefficients,
            F=F,
            hessian=hessian,
            valid=False,
            basis_terms=tuple(self.basis.terms),
            rms_residual=None,
            normalized_residual=None,
            condition_number=float(condition_number),
            length_scale=float(length_scale),
            residual_vectors=None,
            order=getattr(self.basis, "order", None),
            effective_dof=effective_dof,
            neighbor_count=neighbor_count,
            basis=self.basis,
            metadata=metadata,
        )


@dataclass
class PolynomialDeformationRegression:
    """Compatibility wrapper around polynomial library regression."""

    order: int = 1
    regularization: float | None = 0.0
    include_intercept: bool = False
    length_scale: str | float = "rms"
    condition_threshold: float = 1.0e12
    weights: WeightSpec = None
    bandwidth: float = 1.0
    penalty_growth: float = 1.0
    min_dof: int = 1

    def __post_init__(self) -> None:
        if self.order < 1:
            raise ValueError("order must be at least 1")

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> PolynomialDeformationResult:
        x0 = np.asarray(X0, dtype=float)
        if x0.ndim != 2:
            raise ValueError("X0 must have shape (dim, n_neighbors)")
        basis = PolynomialBasis(
            order=self.order,
            dim=x0.shape[0],
            include_intercept=self.include_intercept,
        )
        regression = LibraryDeformationRegression(
            basis=basis,
            regularization=self.regularization,
            length_scale=self.length_scale,
            condition_threshold=self.condition_threshold,
            weights=self.weights,
            bandwidth=self.bandwidth,
            penalty_growth=self.penalty_growth,
            min_dof=self.min_dof,
        )
        return regression(x0, X1)


@dataclass
class AnchoredGPDeformationRegression:
    """Local anchored Gaussian-process/RKHS deformation regression."""

    kernel_length_scale: float = 1.0
    regularization: float | None = 1.0e-8
    signal_variance: float = 1.0
    length_scale: str | float = "rms"
    condition_threshold: float = 1.0e12
    weights: WeightSpec = None
    """Neighbourhood vector or positive-semidefinite weight matrix.

    The GP minimizes ``||W^(1/2) (Y - f)||_F^2``.  For an invertible diagonal
    matrix this is algebraically the familiar heteroscedastic-noise form
    ``K0 + lambda * diag(1/w)``.  The square-root formulation also supports
    non-diagonal and singular PSD matrices, without assigning a fictitious
    finite noise variance to a zero-weight direction.  Uniform weighting
    remains the original ``K0 + lambda I`` model.
    """

    bandwidth: float = 1.0
    """Weight-kernel bandwidth in units of the neighbourhood length scale."""

    prior_mean: str = "linear"
    """GP mean function: ``"linear"`` (the production default),
    ``"quadratic"``, ``"identity"`` or ``"zero"``.

    The default is the weighted, unregularized first-order LGR fit on the
    same neighbourhood and with the same weights as the GP. The process then
    models only the nonlinear residual, and the fitted prior Jacobian is
    restored when derivatives are extracted. This is the linear two-point
    mean derived in the manuscript; unlike an identity mean, it remains
    equivariant under a time-dependent rotation.

    ``"quadratic"`` extends the same construction to a second-order LGR fit.
    ``"zero"`` and ``"identity"`` are retained only for controlled
    sensitivity comparisons and backwards-compatible reproductions. The
    neighbourhood must support a polynomial prior outright (``P + 1``
    effective neighbours); otherwise the result is invalid with reason
    ``"insufficient_neighbors_for_prior"``. Posterior variances condition on
    the fitted prior and do not include its own sampling variance.
    """

    compute_hessian: bool = True
    compute_uncertainty: bool = True
    """Compute posterior latent variances for the prediction and derivatives.

    This is on by default for backwards compatibility, but it is by far the
    most expensive part of the local fit: it solves ``K_reg`` against the full
    ``n x n`` kernel matrix, and on typical BLAS builds that many-RHS solve
    degrades sharply somewhere above ``n ~ 100`` -- measured at roughly 0.2 ms
    at ``n = 80`` and 100 ms at ``n = 128``, while the same factorization with
    two right-hand sides stays under 0.2 ms. Set ``False`` when only the point
    estimate is needed; field-scale runs pay this once per particle per
    interval.
    """

    @property
    def name(self) -> str:
        return "anchored_rbf_gp"

    def __post_init__(self) -> None:
        if self.kernel_length_scale <= 0:
            raise ValueError("kernel_length_scale must be positive")
        if self.signal_variance <= 0:
            raise ValueError("signal_variance must be positive")
        if self.regularization is not None and self.regularization < 0:
            raise ValueError("regularization must be non-negative")
        if self.prior_mean not in PRIOR_MEANS:
            raise ValueError(f"unknown prior_mean: {self.prior_mean!r}")

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> LocalLibraryDeformationResult:
        x0 = np.asarray(X0, dtype=float)
        x1 = np.asarray(X1, dtype=float)
        if x0.ndim != 2 or x1.ndim != 2 or x0.shape != x1.shape:
            raise ValueError("X0 and X1 must have matching shape (dim, n_neighbors)")

        dim, n_neighbors = x0.shape
        coeff_nan = np.full((dim, n_neighbors), np.nan, dtype=float)
        F_nan = np.full((dim, dim), np.nan, dtype=float)
        hessian_nan = (
            np.full((dim, dim, dim), np.nan, dtype=float)
            if self.compute_hessian
            else None
        )

        if n_neighbors < dim:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "insufficient_neighbors",
                math.nan,
                math.nan,
            )
        if not (np.all(np.isfinite(x0)) and np.all(np.isfinite(x1))):
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "non_finite_inputs",
                math.nan,
                math.nan,
            )
        if np.linalg.matrix_rank(x0) < dim:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "rank_deficient_coordinates",
                math.nan,
                math.nan,
            )

        h = _compute_length_scale(x0, self.length_scale)
        if not np.isfinite(h) or h <= np.finfo(float).eps:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "degenerate_length_scale",
                math.nan,
                h,
            )

        # The normalized residual is rho / h with h the initial-neighbourhood
        # RMS radius (manuscript convention); the prior itself is handled once
        # the weights are known, below.
        xi = x0.T / h
        K0 = _anchored_rbf_kernel(
            xi,
            xi,
            kernel_length_scale=self.kernel_length_scale,
            signal_variance=self.signal_variance,
        )
        if not np.all(np.isfinite(K0)):
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "non_finite_kernel",
                math.nan,
                h,
            )

        weight_matrix = neighbourhood_weight_matrix(
            xi, self.weights, bandwidth=self.bandwidth
        )
        weight_total = float(np.trace(weight_matrix))
        if not np.isfinite(weight_total) or weight_total <= 0.0:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "degenerate_weights",
                math.nan,
                h,
            )
        weight_sqrt = psd_matrix_sqrt(weight_matrix, validate=False)
        n_effective = float(weight_matrix_effective_sample_size(weight_matrix))
        # Universal kriging: the GP fits the deviation from the prior mean and
        # the mean's own jet is added back at extraction below. The identity
        # contributes I to F and nothing else; a polynomial prior contributes
        # its fitted F and, at order 2, its Hessian. The polynomial fit is
        # plain weighted least squares with the GP's own weights and no
        # ridge -- the ridge-free fit is what transforms exactly under a frame
        # change, and hence what makes the whole estimator equivariant.
        prior_F = np.zeros((dim, dim), dtype=float)
        prior_hessian = np.zeros((dim, dim, dim), dtype=float)
        prior_coefficients: np.ndarray | None = None
        prior_order = _POLYNOMIAL_PRIOR_ORDER.get(self.prior_mean)
        if self.prior_mean == "identity":
            x1 = x1 - x0
            prior_F = np.eye(dim)
        elif prior_order is not None:
            prior_basis = PolynomialBasis(order=prior_order, dim=dim)
            psi = prior_basis.evaluate(xi)
            if n_effective < len(prior_basis.terms) + 1:
                return self._invalid(
                    coeff_nan,
                    F_nan,
                    hessian_nan,
                    "insufficient_neighbors_for_prior",
                    math.nan,
                    h,
                )
            solution = _solve_weighted_ridge(
                weight_sqrt @ psi,
                weight_sqrt @ x1.T,
                0.0,
            )
            if not np.all(np.isfinite(solution)):
                return self._invalid(
                    coeff_nan,
                    F_nan,
                    hessian_nan,
                    "prior_fit_failed",
                    math.nan,
                    h,
                )
            prior_coefficients = solution.T                      # (dim, P)
            x1 = x1 - (psi @ solution).T
            prior_F = _extract_first_derivative(prior_coefficients, prior_basis, h, dim)
            if prior_order >= 2:
                prior_hessian = _extract_second_derivative(
                    prior_coefficients, prior_basis, h, dim
                )

        reg = float(self.regularization or 0.0)
        # In the transformed observations z = W^(1/2)y, kernel ridge solves
        # (W^(1/2) K0 W^(1/2) + gamma n I) beta = W^(1/2)y and alpha =
        # W^(1/2) beta.  For an invertible diagonal W this is exactly the old
        # K0 + gamma n W^-1 formulation, while this form also admits singular
        # PSD matrices without inventing an inverse in their nullspace.
        reg_eff = reg * n_neighbors
        observed_kernel = weight_sqrt @ K0 @ weight_sqrt
        K_reg = observed_kernel + reg_eff * np.eye(n_neighbors)
        # One SVD for rank, conditioning *and* the effective degrees of
        # freedom. `matrix_rank` and `cond` each ran a full SVD of their own,
        # and together they cost more than the solve they were guarding.
        singular = np.linalg.svd(K_reg, compute_uv=False)
        rank = int(np.sum(singular > singular[0] * n_neighbors * np.finfo(float).eps))
        condition = (
            float(singular[0] / singular[-1]) if rank == n_neighbors else math.inf
        )
        # Effective dof = tr(S), where the smoother has the same trace as
        # W^(1/2) K0 W^(1/2) K_reg^-1.  This is the GP analogue of a library
        # term count for the residual-dof correction.
        if rank < n_neighbors:
            effective_dof = math.nan
        else:
            try:
                effective_dof = float(
                    np.trace(np.linalg.solve(K_reg, observed_kernel))
                )
            except np.linalg.LinAlgError:
                effective_dof = math.nan
        # A polynomial prior is fitted from the same data and consumes its
        # term count on top of the smoother's trace.
        if prior_coefficients is not None:
            effective_dof += float(prior_coefficients.shape[1])
        if rank < n_neighbors:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "rank_deficient_kernel",
                condition,
                h,
                rank=rank,
            )
        if not np.isfinite(condition) or condition > self.condition_threshold:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "ill_conditioned_kernel",
                condition,
                h,
                rank=rank,
            )

        try:
            beta = np.linalg.solve(K_reg, weight_sqrt @ x1.T)
            alpha_t = weight_sqrt @ beta
        except np.linalg.LinAlgError:
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "solve_failed",
                condition,
                h,
                rank=rank,
            )
        coefficients = alpha_t.T

        d1 = _anchored_rbf_d1_at_zero(
            xi,
            kernel_length_scale=self.kernel_length_scale,
            signal_variance=self.signal_variance,
        )
        F = coefficients @ d1.T / h + prior_F
        hessian = None
        if self.compute_hessian:
            d2 = _anchored_rbf_d2_at_zero(
                xi,
                kernel_length_scale=self.kernel_length_scale,
                signal_variance=self.signal_variance,
            )
            hessian = np.tensordot(coefficients, d2, axes=([1], [2])) / (h**2) + prior_hessian

        predicted = K0 @ alpha_t
        residual_vectors = x1.T - predicted
        uncertainty = (
            _anchored_gp_uncertainty(
                xi,
                K0,
                K_reg,
                observation_transform=weight_sqrt,
                dim=dim,
                h=h,
                kernel_length_scale=self.kernel_length_scale,
                signal_variance=self.signal_variance,
                compute_hessian=self.compute_hessian,
            )
            if self.compute_uncertainty
            else None
        )
        if not (
            np.all(np.isfinite(coefficients))
            and np.all(np.isfinite(F))
            and (hessian is None or np.all(np.isfinite(hessian)))
            and np.all(np.isfinite(residual_vectors))
            and (uncertainty is None or uncertainty.is_finite())
        ):
            return self._invalid(
                coeff_nan,
                F_nan,
                hessian_nan,
                "non_finite_outputs",
                condition,
                h,
                rank=rank,
            )

        rms = float(weighted_residual_rms(residual_vectors, weight_matrix))
        normalized = rms / h

        return LocalLibraryDeformationResult(
            basis_name=self.name,
            coefficients=coefficients,
            F=F,
            hessian=hessian,
            valid=True,
            basis_terms=tuple(),
            rms_residual=rms,
            normalized_residual=float(normalized),
            condition_number=condition,
            length_scale=float(h),
            residual_vectors=residual_vectors,
            prediction_variance=None if uncertainty is None else uncertainty.prediction_variance,
            F_variance=None if uncertainty is None else uncertainty.F_variance,
            hessian_variance=None if uncertainty is None else uncertainty.hessian_variance,
            order=None,
            effective_dof=effective_dof,
            neighbor_count=n_effective,
            local_coordinates=x0,
            metadata={
                "rank": rank,
                "neighbor_count": n_neighbors,
                "effective_sample_size": n_effective,
                "effective_dof": effective_dof,
                "residual_dof": n_effective - effective_dof,
                "weights": _weight_label(self.weights),
                "bandwidth": float(self.bandwidth),
                "prior_mean": self.prior_mean,
                # What `predict` needs to evaluate a polynomial prior at new
                # points; absent for the identity and zero means.
                "prior_order": prior_order,
                "prior_coefficients": prior_coefficients,
                "kernel": "rbf",
                "kernel_length_scale": float(self.kernel_length_scale),
                "signal_variance": float(self.signal_variance),
                "regularization": reg,
                "posterior_noise_variance": reg,
                "uncertainty": (
                    "gp_latent_posterior_variance" if uncertainty is not None else "not_computed"
                ),
                "length_scale_mode": self.length_scale,
                "anchored": True,
            },
        )

    def _invalid(
        self,
        coefficients: np.ndarray,
        F: np.ndarray,
        hessian: np.ndarray | None,
        reason: str,
        condition_number: float,
        length_scale: float,
        *,
        rank: int | None = None,
    ) -> LocalLibraryDeformationResult:
        metadata: dict[str, Any] = {
            "reason": reason,
            "kernel": "rbf",
            "prior_mean": self.prior_mean,
            "kernel_length_scale": float(self.kernel_length_scale),
            "signal_variance": float(self.signal_variance),
            "regularization": float(self.regularization or 0.0),
            "length_scale_mode": self.length_scale,
            "weights": _weight_label(self.weights),
            "bandwidth": float(self.bandwidth),
            "anchored": True,
        }
        if rank is not None:
            metadata["rank"] = rank
        return LocalLibraryDeformationResult(
            basis_name=self.name,
            coefficients=coefficients,
            F=F,
            hessian=hessian,
            valid=False,
            basis_terms=tuple(),
            rms_residual=None,
            normalized_residual=None,
            condition_number=float(condition_number),
            length_scale=float(length_scale),
            residual_vectors=None,
            order=None,
            metadata=metadata,
        )


@dataclass(frozen=True)
class LibraryDeformationResult:
    """Array-level result from experimental library deformation regression."""

    F: np.ndarray
    coefficients: np.ndarray
    valid: np.ndarray
    time_start: np.ndarray
    time_end: np.ndarray
    dt: np.ndarray
    time_indices: tuple[tuple[int, int], ...]
    neighbor_indices: np.ndarray
    neighbor_mask: np.ndarray
    basis_terms: tuple[tuple[int, ...], ...]
    basis_name: str
    hessian: np.ndarray | None = None
    rms_residual: np.ndarray | None = None
    normalized_residual: np.ndarray | None = None
    condition_number: np.ndarray | None = None
    length_scale: np.ndarray | None = None
    residual_vectors: np.ndarray | None = None
    prediction_variance: np.ndarray | None = None
    F_variance: np.ndarray | None = None
    hessian_variance: np.ndarray | None = None
    effective_dof: np.ndarray | None = None
    neighbor_count: np.ndarray | None = None
    residual_distribution: Mapping[str, np.ndarray] = field(default_factory=dict)
    trajectory: TrajectoryData | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def dof_scale(self) -> np.ndarray | None:
        r"""Per-fit :math:`\sqrt{K/(K-\nu)}`, or ``None`` if dof is unknown.

        See :attr:`LocalLibraryDeformationResult.dof_scale`; ``nan`` marks
        fits with no residual degrees of freedom.
        """

        if self.effective_dof is None or self.neighbor_count is None:
            return None
        count = np.asarray(self.neighbor_count, dtype=float)
        dof = count - np.asarray(self.effective_dof, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            scale = np.sqrt(np.where(dof > 0.0, count / dof, np.nan))
        return scale

    @property
    def dof_residual(self) -> np.ndarray | None:
        """RMS residual corrected for the parameters each fit consumed."""

        scale = self.dof_scale
        if scale is None or self.rms_residual is None:
            return None
        return self.rms_residual * scale

    @property
    def normalized_dof_residual(self) -> np.ndarray | None:
        """Dimensionless residual corrected for fitted degrees of freedom."""

        scale = self.dof_scale
        if scale is None or self.normalized_residual is None:
            return None
        return self.normalized_residual * scale

    def to_deformation_result(self) -> DeformationResult:
        """Convert to the stable deformation result surface."""

        return DeformationResult(
            F=self.F,
            valid=self.valid,
            time_start=self.time_start,
            time_end=self.time_end,
            dt=self.dt,
            time_indices=self.time_indices,
            neighbor_indices=self.neighbor_indices,
            neighbor_mask=self.neighbor_mask,
            trajectory=self.trajectory,
            metadata={
                **dict(self.metadata),
                "regression": self.basis_name,
                "experimental_result": "library_deformation",
            },
        )

    def to_error_result(self) -> ErrorResult:
        """Expose nonlinear library residuals with the stable error shape."""

        if self.rms_residual is None:
            rms = np.full(self.valid.shape, np.nan, dtype=float)
        else:
            rms = self.rms_residual
        valid = self.valid & np.isfinite(rms)
        return ErrorResult(
            rms_residual=rms,
            valid=valid,
            normalized_residual=self.normalized_residual,
            residual_vectors=self.residual_vectors,
            residual_distribution=self.residual_distribution,
            directional_error=None,
            error_tensor=None,
            metadata={
                "kind": "library_deformation_residual",
                "backend": "numpy",
                "basis": self.basis_name,
            },
        )


@dataclass(frozen=True)
class ModelSelectionDeformationResult:
    """Result from one local model-selection deformation fit."""

    F: np.ndarray
    valid: bool
    selected_model: str | None
    candidate_diagnostics: Mapping[str, Mapping[str, Any]]
    coefficients: np.ndarray | None = None
    hessian: np.ndarray | None = None
    rms_residual: float | None = None
    normalized_residual: float | None = None
    condition_number: float | None = None
    length_scale: float | None = None
    prediction_variance: np.ndarray | None = None
    F_variance: np.ndarray | None = None
    hessian_variance: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def jacobian(self) -> np.ndarray:
        """Compatibility alias for the selected deformation gradient."""

        return self.F


@dataclass
class ModelSelectionDeformationEstimator:
    """Select among first-order, polynomial, and anchored-GP local models."""

    candidate_models: tuple[str, ...] = (
        "first_order",
        "polynomial_order_2",
        "polynomial_order_4",
        "anchored_gp",
    )
    validation_fraction: float = 0.25
    min_improvement: float = 0.05
    regularization: float | None = 0.0
    length_scale: str | float = "rms"
    condition_threshold: float = 1.0e12
    kernel_length_scale: float = 1.0
    gp_regularization: float | None = 1.0e-8
    signal_variance: float = 1.0
    gp_prior_mean: str = "linear"
    random_state: int | None = 0

    @property
    def name(self) -> str:
        return "model_selection"

    def __post_init__(self) -> None:
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in [0, 1)")
        if self.min_improvement < 0.0:
            raise ValueError("min_improvement must be non-negative")

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> ModelSelectionDeformationResult:
        x0 = np.asarray(X0, dtype=float)
        x1 = np.asarray(X1, dtype=float)
        if x0.ndim != 2 or x1.ndim != 2 or x0.shape != x1.shape:
            raise ValueError("X0 and X1 must have matching shape (dim, n_neighbors)")

        dim, n_neighbors = x0.shape
        F_nan = np.full((dim, dim), np.nan, dtype=float)
        if not (np.all(np.isfinite(x0)) and np.all(np.isfinite(x1))):
            return ModelSelectionDeformationResult(
                F=F_nan,
                valid=False,
                selected_model=None,
                candidate_diagnostics={},
                metadata={"reason": "non_finite_inputs"},
            )

        train_idx, validation_idx = _train_validation_indices(
            n_neighbors,
            self.validation_fraction,
            self.random_state,
        )
        diagnostics: dict[str, Mapping[str, Any]] = {}
        candidates: list[tuple[str, LocalLibraryDeformationResult, float]] = []

        for model_name in self.candidate_models:
            local = self._fit_candidate(model_name, x0[:, train_idx], x1[:, train_idx])
            score = math.inf
            if local.valid:
                score = _candidate_validation_score(
                    local,
                    x0[:, validation_idx],
                    x1[:, validation_idx],
                )
            diagnostics[model_name] = {
                "valid": bool(local.valid),
                "validation_residual": float(score),
                "training_rms_residual": local.rms_residual,
                "normalized_residual": local.normalized_residual,
                "condition_number": local.condition_number,
                "length_scale": local.length_scale,
                "reason": local.metadata.get("reason"),
                "neighbor_count": int(train_idx.size),
                "validation_count": int(validation_idx.size),
            }
            if local.valid and np.isfinite(score):
                candidates.append((model_name, local, float(score)))

        if not candidates:
            return ModelSelectionDeformationResult(
                F=F_nan,
                valid=False,
                selected_model=None,
                candidate_diagnostics=diagnostics,
                metadata={"reason": "no_valid_candidates"},
            )

        selected_name, selected, selected_score = candidates[0]
        for model_name, local, score in candidates[1:]:
            if score <= selected_score * (1.0 - self.min_improvement):
                selected_name, selected, selected_score = model_name, local, score

        return ModelSelectionDeformationResult(
            F=np.asarray(selected.F, dtype=float),
            valid=True,
            selected_model=selected_name,
            candidate_diagnostics=diagnostics,
            coefficients=selected.coefficients,
            hessian=selected.hessian,
            rms_residual=selected.rms_residual,
            normalized_residual=selected.normalized_residual,
            condition_number=selected.condition_number,
            length_scale=selected.length_scale,
            prediction_variance=selected.prediction_variance,
            F_variance=selected.F_variance,
            hessian_variance=selected.hessian_variance,
            metadata={
                "selected_model": selected_name,
                "validation_residual": selected_score,
                "candidate_models": tuple(self.candidate_models),
                "min_improvement": self.min_improvement,
                "validation_fraction": self.validation_fraction,
            },
        )

    def _fit_candidate(
        self,
        model_name: str,
        X0: np.ndarray,
        X1: np.ndarray,
    ) -> LocalLibraryDeformationResult:
        name = model_name.lower()
        if name in {"first_order", "linear", "lgr", "polynomial_order_1"}:
            return PolynomialDeformationRegression(
                order=1,
                regularization=self.regularization,
                length_scale=self.length_scale,
                condition_threshold=self.condition_threshold,
            )(X0, X1)
        if name.startswith("polynomial_order_"):
            order = int(name.rsplit("_", 1)[1])
            return PolynomialDeformationRegression(
                order=order,
                regularization=self.regularization,
                length_scale=self.length_scale,
                condition_threshold=self.condition_threshold,
            )(X0, X1)
        if name in {"anchored_gp", "anchored_rbf_gp", "gp"}:
            return AnchoredGPDeformationRegression(
                kernel_length_scale=self.kernel_length_scale,
                regularization=self.gp_regularization,
                signal_variance=self.signal_variance,
                length_scale=self.length_scale,
                condition_threshold=self.condition_threshold,
                prior_mean=self.gp_prior_mean,
            )(X0, X1)
        raise ValueError(f"unsupported candidate model: {model_name!r}")


def fit_library_deformation(
    trajectories: TrajectoryData | np.ndarray,
    neighbors: NeighborResult | np.ndarray | None = None,
    *,
    times: np.ndarray | None = None,
    observed_mask: np.ndarray | None = None,
    basis: LocalBasis | None = None,
    order: int = 1,
    include_intercept: bool = False,
    start_time: float | None = None,
    end_time: float | None = None,
    start_index: int | None = None,
    end_index: int | None = None,
    step_time: float | None = None,
    step_stride: int | None = None,
    k_neighbors: int | None = None,
    regularization: float | None = 0.0,
    length_scale: str | float = "rms",
    condition_threshold: float = 1.0e12,
    weights: WeightSpec = None,
    bandwidth: float = 1.0,
    penalty_growth: float = 1.0,
    min_dof: int = 1,
    keep_residual_vectors: bool = False,
    backend: str = "numpy",
) -> LibraryDeformationResult:
    """Fit experimental library deformation models over trajectory arrays.

    The analysis window is given either as ``start_time``/``end_time`` (values
    matched against ``times``) or as ``start_index``/``end_index`` (row
    positions), never both.
    """

    if backend != "numpy":
        raise ValueError("library deformation regression currently supports only NumPy")

    traj = as_trajectory_data(trajectories, times, observed_mask)
    intervals = _select_time_indices(
        traj,
        start_time,
        end_time,
        step_time=step_time,
        step_stride=step_stride,
        start_index=start_index,
        end_index=end_index,
    )
    dim = traj.dim
    if basis is None:
        basis = PolynomialBasis(order=order, dim=dim, include_intercept=include_intercept)
    terms = tuple(basis.terms)
    n_terms = len(terms)
    if n_terms == 0:
        raise ValueError("basis must contain at least one term")

    n_particles = traj.n_particles
    n_intervals = len(intervals)
    if neighbors is None:
        default_k = max(n_terms, 2 * dim, dim)
        k = (
            k_neighbors
            if k_neighbors is not None
            else max(1, min(default_k, max(1, n_particles - 1)))
        )
        neighbor_result = build_knn_neighbors(traj, k=k, time_indices=intervals)
        neighbor_indices = neighbor_result.indices
        neighbor_mask = neighbor_result.mask
    elif isinstance(neighbors, NeighborResult):
        neighbor_indices = np.asarray(neighbors.indices, dtype=int)
        neighbor_mask = np.asarray(neighbors.mask, dtype=bool)
    else:
        neighbor_indices = np.asarray(neighbors, dtype=int)
        neighbor_mask = neighbor_indices >= 0

    if neighbor_indices.shape[:2] != (n_particles, n_intervals):
        raise ValueError("neighbors must have shape (n_particles, n_intervals, k)")
    if neighbor_indices.shape != neighbor_mask.shape:
        raise ValueError("neighbor indices and mask must have the same shape")

    k_capacity = neighbor_indices.shape[2]
    F = np.full((n_particles, n_intervals, dim, dim), np.nan, dtype=float)
    coefficients = np.full(
        (n_particles, n_intervals, dim, n_terms),
        np.nan,
        dtype=float,
    )
    hessian = (
        np.full((n_particles, n_intervals, dim, dim, dim), np.nan, dtype=float)
        if _basis_has_second_derivative(basis)
        else None
    )
    valid_out = np.zeros((n_particles, n_intervals), dtype=bool)
    rms = np.full((n_particles, n_intervals), np.nan, dtype=float)
    normalized = np.full((n_particles, n_intervals), np.nan, dtype=float)
    condition = np.full((n_particles, n_intervals), np.nan, dtype=float)
    length = np.full((n_particles, n_intervals), np.nan, dtype=float)
    effective_dof = np.full((n_particles, n_intervals), np.nan, dtype=float)
    neighbor_count = np.zeros((n_particles, n_intervals), dtype=float)
    F_variance = np.full((n_particles, n_intervals, dim, dim), np.nan, dtype=float)
    residual_vectors = (
        np.full((n_particles, n_intervals, k_capacity, dim), np.nan, dtype=float)
        if keep_residual_vectors
        else None
    )
    residual_distribution = _empty_distribution(n_particles, n_intervals)
    local_regression = LibraryDeformationRegression(
        basis=basis,
        regularization=regularization,
        length_scale=length_scale,
        condition_threshold=condition_threshold,
        weights=weights,
        bandwidth=bandwidth,
        penalty_growth=penalty_growth,
        min_dof=min_dof,
    )

    # The batched polynomial kernel now accepts the entire weight surface:
    # named kernels, vectors, and full PSD matrices.  Only a genuinely custom
    # basis or intercept needs the per-neighbourhood reference path.
    weight_label = weights
    is_polynomial = _is_complete_polynomial_basis(basis, dim)
    d2 = basis.derivative(2) if hessian is not None else None

    for interval_idx, (idx0, idx1) in enumerate(intervals):
        interval_valid = traj.observed_mask[:, idx0] & traj.observed_mask[:, idx1]
        pos0 = traj.positions[:, idx0, :]
        pos1 = traj.positions[:, idx1, :]

        # Gather every neighbourhood of this interval into one rectangular
        # (n_particles, k, dim) batch and solve them together. The previous
        # implementation called the per-neighbourhood reference class in a
        # Python loop -- at the paper's own production scale (5000 particles,
        # 100 intervals) that is half a million Python-level solves, which is
        # why the flow figures bypassed this function entirely and called the
        # batched kernel directly. Ragged neighbourhoods are handled by the
        # mask, so nothing is lost.
        neigh = neighbor_indices[:, interval_idx, :]
        usable = (
            neighbor_mask[:, interval_idx, :]
            & (neigh >= 0)
            & interval_valid[:, None]
        )
        safe = np.where(usable, neigh, 0)
        usable &= interval_valid[safe]

        dx0 = np.where(usable[..., None], pos0[safe] - pos0[:, None, :], 0.0)
        dx1 = np.where(usable[..., None], pos1[safe] - pos1[:, None, :], 0.0)

        if is_polynomial:
            fit = batched_polynomial_deformation(
                dx0, dx1, order=basis.order, mask=usable,
                ridge=float(regularization or 0.0),
                condition_threshold=condition_threshold,
                min_dof=min_dof, weight_kernel=weight_label,
                bandwidth=bandwidth, penalty_growth=penalty_growth,
                return_residual_vectors=True,
            )
        else:
            fit = _batched_library_fallback(
                dx0, dx1, usable, local_regression, k_capacity
            )

        attempted = interval_valid & usable.any(axis=1)
        # The reference class reports only what it knew at the point of
        # failure, and a neighbourhood rejected for having too few neighbours
        # is rejected before its geometry is ever measured. Mirror that, so a
        # validity map cannot show a length scale for a fit that was never
        # attempted -- and so the two paths agree field for field.
        needed = fit["effective_dof"] + max(0, min_dof)
        # Diagnostics follow one rule in both paths: record whatever was
        # measurable before the fit was rejected. Below the raw neighbour
        # count the neighbourhood is thrown out before its geometry is ever
        # measured, so nothing is recorded; past that the length scale and
        # the counts are known; the condition number needs the effective
        # count to clear the gate as well, because otherwise no system was
        # assembled to be conditioned.
        raw_enough = attempted & (fit["neighbor_count"] >= needed)
        eff_enough = raw_enough & (fit["effective_sample_size"] >= needed)
        length[raw_enough, interval_idx] = fit["length_scale"][raw_enough]
        neighbor_count[raw_enough, interval_idx] = (
            fit["effective_sample_size"][raw_enough]
        )
        effective_dof[raw_enough, interval_idx] = fit["effective_dof"][raw_enough]
        condition[eff_enough, interval_idx] = fit["condition"][eff_enough]

        ok = attempted & fit["valid"]
        if not np.any(ok):
            continue
        valid_out[ok, interval_idx] = True
        F[ok, interval_idx] = fit["F"][ok]
        # Batched coefficients are (n, P, dim); the result surface is
        # (n, dim, P), matching the reference class.
        coefficients[ok, interval_idx] = np.moveaxis(fit["coefficients"][ok], 1, 2)
        rms[ok, interval_idx] = fit["residual"][ok]
        normalized[ok, interval_idx] = fit["normalized_residual"][ok]
        if fit.get("F_variance") is not None:
            F_variance[ok, interval_idx] = fit["F_variance"][ok]
        if hessian is not None and d2 is not None:
            scale = fit["length_scale"][ok] ** 2
            hessian[ok, interval_idx] = np.einsum(
                "npd,abp->ndab", fit["coefficients"][ok], d2
            ) / scale[:, None, None, None]

        vectors = fit["residual_vectors"]
        norms = np.where(usable, np.linalg.norm(vectors, axis=2), np.nan)
        _fill_distribution_batch(
            residual_distribution, interval_idx, norms, usable, ok
        )
        if residual_vectors is not None:
            width = min(vectors.shape[1], k_capacity)
            residual_vectors[ok, interval_idx, :width] = np.where(
                usable[ok, :width, None], vectors[ok, :width], np.nan
            )

    time_start = np.array([traj.times[i0] for i0, _ in intervals], dtype=float)
    time_end = np.array([traj.times[i1] for _, i1 in intervals], dtype=float)
    return LibraryDeformationResult(
        F=F,
        coefficients=coefficients,
        valid=valid_out,
        time_start=time_start,
        time_end=time_end,
        dt=time_end - time_start,
        time_indices=intervals,
        neighbor_indices=neighbor_indices,
        neighbor_mask=neighbor_mask,
        basis_terms=terms,
        basis_name=basis.name,
        hessian=hessian,
        rms_residual=rms,
        normalized_residual=normalized,
        condition_number=condition,
        length_scale=length,
        residual_vectors=residual_vectors,
        F_variance=F_variance,
        effective_dof=effective_dof,
        neighbor_count=neighbor_count,
        residual_distribution=residual_distribution,
        trajectory=traj,
        metadata={
            "backend": "numpy",
            "regression": "library_deformation",
            "min_dof": int(min_dof),
            "basis": basis.name,
            "basis_terms": terms,
            "regularization": regularization,
            "length_scale": length_scale,
            "condition_threshold": condition_threshold,
            "weights": _weight_label(weights),
            "bandwidth": float(bandwidth),
            "penalty_growth": float(penalty_growth),
        },
    )


def fit_anchored_gp_deformation(
    trajectories: TrajectoryData | np.ndarray,
    neighbors: NeighborResult | np.ndarray | None = None,
    *,
    times: np.ndarray | None = None,
    observed_mask: np.ndarray | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
    start_index: int | None = None,
    end_index: int | None = None,
    step_time: float | None = None,
    step_stride: int | None = None,
    k_neighbors: int | None = None,
    kernel_length_scale: float = 1.0,
    regularization: float | None = 1.0e-8,
    signal_variance: float = 1.0,
    length_scale: str | float = "rms",
    condition_threshold: float = 1.0e12,
    weights: WeightSpec = None,
    bandwidth: float = 1.0,
    prior_mean: str = "linear",
    compute_hessian: bool = True,
    keep_residual_vectors: bool = False,
    backend: str = "numpy",
) -> LibraryDeformationResult:
    """Fit anchored RBF GP/RKHS deformation models over trajectory arrays.

    The analysis window is given either as ``start_time``/``end_time`` (values
    matched against ``times``) or as ``start_index``/``end_index`` (row
    positions), never both.
    """

    if backend != "numpy":
        raise ValueError("anchored GP deformation regression currently supports only NumPy")

    traj = as_trajectory_data(trajectories, times, observed_mask)
    intervals = _select_time_indices(
        traj,
        start_time,
        end_time,
        step_time=step_time,
        step_stride=step_stride,
        start_index=start_index,
        end_index=end_index,
    )
    dim = traj.dim
    n_particles = traj.n_particles
    n_intervals = len(intervals)

    if neighbors is None:
        default_k = max(8, 4 * dim)
        k = (
            k_neighbors
            if k_neighbors is not None
            else max(1, min(default_k, max(1, n_particles - 1)))
        )
        neighbor_result = build_knn_neighbors(traj, k=k, time_indices=intervals)
        neighbor_indices = neighbor_result.indices
        neighbor_mask = neighbor_result.mask
    elif isinstance(neighbors, NeighborResult):
        neighbor_indices = np.asarray(neighbors.indices, dtype=int)
        neighbor_mask = np.asarray(neighbors.mask, dtype=bool)
    else:
        neighbor_indices = np.asarray(neighbors, dtype=int)
        neighbor_mask = neighbor_indices >= 0

    if neighbor_indices.shape[:2] != (n_particles, n_intervals):
        raise ValueError("neighbors must have shape (n_particles, n_intervals, k)")
    if neighbor_indices.shape != neighbor_mask.shape:
        raise ValueError("neighbor indices and mask must have the same shape")

    k_capacity = neighbor_indices.shape[2]
    F = np.full((n_particles, n_intervals, dim, dim), np.nan, dtype=float)
    coefficients = np.full(
        (n_particles, n_intervals, dim, k_capacity),
        np.nan,
        dtype=float,
    )
    hessian = (
        np.full((n_particles, n_intervals, dim, dim, dim), np.nan, dtype=float)
        if compute_hessian
        else None
    )
    hessian_variance = (
        np.full((n_particles, n_intervals, dim, dim, dim), np.nan, dtype=float)
        if compute_hessian
        else None
    )
    valid_out = np.zeros((n_particles, n_intervals), dtype=bool)
    rms = np.full((n_particles, n_intervals), np.nan, dtype=float)
    normalized = np.full((n_particles, n_intervals), np.nan, dtype=float)
    condition = np.full((n_particles, n_intervals), np.nan, dtype=float)
    length = np.full((n_particles, n_intervals), np.nan, dtype=float)
    prediction_variance = np.full(
        (n_particles, n_intervals, k_capacity),
        np.nan,
        dtype=float,
    )
    F_variance = np.full((n_particles, n_intervals, dim, dim), np.nan, dtype=float)
    effective_dof = np.full((n_particles, n_intervals), np.nan, dtype=float)
    neighbor_count = np.zeros((n_particles, n_intervals), dtype=float)
    residual_vectors = (
        np.full((n_particles, n_intervals, k_capacity, dim), np.nan, dtype=float)
        if keep_residual_vectors
        else None
    )
    residual_distribution = _empty_distribution(n_particles, n_intervals)
    local_regression = AnchoredGPDeformationRegression(
        kernel_length_scale=kernel_length_scale,
        regularization=regularization,
        signal_variance=signal_variance,
        length_scale=length_scale,
        condition_threshold=condition_threshold,
        weights=weights,
        bandwidth=bandwidth,
        prior_mean=prior_mean,
        compute_hessian=compute_hessian,
    )

    for interval_idx, (idx0, idx1) in enumerate(intervals):
        interval_valid = traj.observed_mask[:, idx0] & traj.observed_mask[:, idx1]
        pos0 = traj.positions[:, idx0, :]
        pos1 = traj.positions[:, idx1, :]
        for particle_idx in range(n_particles):
            if not interval_valid[particle_idx]:
                continue
            good = neighbor_mask[particle_idx, interval_idx]
            neigh = neighbor_indices[particle_idx, interval_idx, good]
            neigh = neigh[(neigh >= 0) & interval_valid[neigh]]
            if neigh.size == 0:
                continue

            X0 = (pos0[neigh] - pos0[particle_idx]).T
            X1 = (pos1[neigh] - pos1[particle_idx]).T
            local = local_regression(X0, X1)
            condition[particle_idx, interval_idx] = local.condition_number
            length[particle_idx, interval_idx] = local.length_scale
            neighbor_count[particle_idx, interval_idx] = (
                local.neighbor_count if local.neighbor_count is not None else neigh.size
            )
            if local.effective_dof is not None:
                effective_dof[particle_idx, interval_idx] = local.effective_dof
            if not local.valid:
                continue

            count = min(local.coefficients.shape[1], k_capacity)
            F[particle_idx, interval_idx] = local.F
            coefficients[particle_idx, interval_idx, :, :count] = local.coefficients[:, :count]
            if hessian is not None and local.hessian is not None:
                hessian[particle_idx, interval_idx] = local.hessian
            if local.prediction_variance is not None:
                prediction_variance[particle_idx, interval_idx, :count] = (
                    local.prediction_variance[:count]
                )
            if local.F_variance is not None:
                F_variance[particle_idx, interval_idx] = local.F_variance
            if hessian_variance is not None and local.hessian_variance is not None:
                hessian_variance[particle_idx, interval_idx] = local.hessian_variance
            rms[particle_idx, interval_idx] = float(local.rms_residual)
            normalized[particle_idx, interval_idx] = float(local.normalized_residual)
            if local.residual_vectors is not None:
                norms = np.linalg.norm(local.residual_vectors, axis=1)
                _fill_distribution(residual_distribution, particle_idx, interval_idx, norms)
                if residual_vectors is not None:
                    residual_vectors[particle_idx, interval_idx, :count] = (
                        local.residual_vectors[:count]
                    )
            valid_out[particle_idx, interval_idx] = True

    time_start = np.array([traj.times[i0] for i0, _ in intervals], dtype=float)
    time_end = np.array([traj.times[i1] for _, i1 in intervals], dtype=float)
    return LibraryDeformationResult(
        F=F,
        coefficients=coefficients,
        valid=valid_out,
        time_start=time_start,
        time_end=time_end,
        dt=time_end - time_start,
        time_indices=intervals,
        neighbor_indices=neighbor_indices,
        neighbor_mask=neighbor_mask,
        basis_terms=tuple(),
        basis_name=local_regression.name,
        hessian=hessian,
        rms_residual=rms,
        normalized_residual=normalized,
        condition_number=condition,
        length_scale=length,
        residual_vectors=residual_vectors,
        prediction_variance=prediction_variance,
        F_variance=F_variance,
        hessian_variance=hessian_variance,
        effective_dof=effective_dof,
        neighbor_count=neighbor_count,
        residual_distribution=residual_distribution,
        trajectory=traj,
        metadata={
            "backend": "numpy",
            "regression": "anchored_gp_deformation",
            "basis": local_regression.name,
            "basis_terms": tuple(),
            "kernel": "rbf",
            "kernel_length_scale": float(kernel_length_scale),
            "signal_variance": float(signal_variance),
            "regularization": regularization,
            "posterior_noise_variance": regularization,
            "uncertainty": "gp_latent_posterior_variance",
            "length_scale": length_scale,
            "condition_threshold": condition_threshold,
            "weights": _weight_label(weights),
            "bandwidth": float(bandwidth),
            "prior_mean": prior_mean,
            "anchored": True,
        },
    )


def _fill_distribution_batch(
    dist: dict[str, np.ndarray],
    interval_idx: int,
    norms: np.ndarray,
    usable: np.ndarray,
    rows: np.ndarray,
) -> None:
    """Residual-norm summaries for every particle of one interval at once.

    ``norms`` is ``(n_particles, k)`` with NaN outside each neighbourhood, so
    the ``nan``-aware reductions handle ragged neighbourhoods without a
    per-particle loop. That loop was the bottleneck once the fits themselves
    were batched: four ``np.quantile`` calls per particle per interval cost
    more than the linear algebra they were describing.
    """

    if not np.any(rows):
        return
    selected = norms[rows]
    counts = usable[rows].sum(axis=1)
    with warnings.catch_warnings():
        # All-NaN rows are possible when a neighbourhood is entirely masked.
        warnings.simplefilter("ignore", RuntimeWarning)
        dist["count"][rows, interval_idx] = counts
        dist["mean"][rows, interval_idx] = np.nanmean(selected, axis=1)
        dist["median"][rows, interval_idx] = np.nanmedian(selected, axis=1)
        quantiles = np.nanquantile(selected, [0.05, 0.25, 0.75, 0.95], axis=1)
        dist["max"][rows, interval_idx] = np.nanmax(selected, axis=1)
    for key, values in zip(("q05", "q25", "q75", "q95"), quantiles):
        dist[key][rows, interval_idx] = values


def _library_derivative_variance(
    psi: np.ndarray,
    weight_matrix: np.ndarray,
    residual_vectors: np.ndarray,
    basis: LocalBasis,
    h: float,
    dim: int,
    n_effective: float,
    n_terms: int,
    regularization: float,
    penalty: np.ndarray,
    *,
    want_hessian: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    r"""Posterior variance of the extracted derivatives for a library fit.

    The polynomial path is the paper's *primary* method, but until now only
    the anchored GP populated ``F_variance`` -- so error bars were available
    only for the estimator the paper describes as secondary.

    For weighted least squares with homoscedastic noise the coefficient
    covariance is the sandwich

    .. math::

        \operatorname{Cov}(\hat{b}_m)
        = \hat\sigma^2 G^{-1}\bigl(\Psi^\top W^2 \Psi\bigr)G^{-1},
        \qquad G = \Psi^\top W \Psi + \gamma\,\Gamma^2,

    which collapses to :math:`\hat\sigma^2 G^{-1}` for uniform weights. The
    derivative extraction is linear and deterministic, so the gradient
    variance is that covariance pushed through it:

    .. math::

        \operatorname{Var}(\hat{F}_{ma})
        = h^{-2}\bigl[D_1\operatorname{Cov}(\hat b)D_1^\top\bigr]_{aa},

    and likewise for the Hessian with :math:`h^{-4}` and :math:`D_2`. Output
    components share the design and have independent noise, so the variance
    does not depend on ``m`` -- the same structure the GP path reports.

    ``sigma^2`` is the per-component weighted residual variance with the
    residual-dof correction, so it is comparable across library orders for the
    same reason the dof-corrected residual is.
    """

    residual_dof = float(n_effective) - float(n_terms)
    if residual_dof <= 0.0:
        return None, None, None

    weights = np.asarray(weight_matrix, dtype=float)
    residuals = np.asarray(residual_vectors, dtype=float)
    gram_unpenalized = psi.T @ weights @ psi
    gram = gram_unpenalized.copy()
    if regularization > 0.0:
        gram = gram + regularization * np.diag(np.asarray(penalty, dtype=float) ** 2)
    meat = psi.T @ (weights @ weights) @ psi

    try:
        gram_inv = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        return None, None, None

    # Residual degrees of freedom of the *smoother*, not the naive n - P.
    # With hat matrix S = Psi G^-1 Psi^T W,
    #     E[tr(R^T W R)] = sigma^2 tr(W (I - S)^T (I - S))
    #                        = sigma^2 [tr(W) - 2 tr(G^-1 M2) + tr(G^-1 G0 G^-1 M2)]
    # with G0 = Psi^T W Psi and M2 = Psi^T W^2 Psi. For uniform weights and no
    # ridge this collapses to n - P; under weighting it does not, and using
    # n - P there understated sigma_F by about 20% in Monte Carlo.
    smoother_dof = float(
        np.trace(weights)
        - 2.0 * np.trace(gram_inv @ meat)
        + np.trace(gram_inv @ gram_unpenalized @ gram_inv @ meat)
    )
    if not np.isfinite(smoother_dof) or smoother_dof <= 0.0:
        return None, None, None

    weighted_sse = np.einsum("id,ij,jd->", residuals, weights, residuals)
    sigma2 = float(np.maximum(weighted_sse, 0.0) / (float(dim) * smoother_dof))
    cov = sigma2 * (gram_inv @ meat @ gram_inv)
    cov = 0.5 * (cov + cov.T)

    d1 = basis.derivative(1)                       # (dim, P)
    # Full covariance of one row of F. Rows share the design and have
    # independent noise, so Cov(vec_row(F)) = I_d (x) F_covariance -- exactly
    # the Kronecker structure `lgr.metrics.uncertainty.ftle_uncertainty`
    # expects, which is what lets the gradient uncertainty propagate to FTLE.
    F_covariance = (d1 @ cov @ d1.T) / (h**2)
    F_covariance = 0.5 * (F_covariance + F_covariance.T)
    F_variance = np.broadcast_to(
        np.maximum(np.diag(F_covariance), 0.0)[None, :], (dim, dim)
    ).copy()

    hessian_variance = None
    if want_hessian:
        d2 = basis.derivative(2).reshape(dim * dim, -1)   # (dim*dim, P)
        d2_var = np.einsum("ip,pq,iq->i", d2, cov, d2) / (h**4)
        hessian_variance = np.broadcast_to(
            np.maximum(d2_var, 0.0).reshape(dim, dim)[None, :, :], (dim, dim, dim)
        ).copy()
    return F_variance, hessian_variance, F_covariance


def _is_complete_polynomial_basis(basis: LocalBasis, dim: int) -> bool:
    """Can the batched polynomial kernel stand in for this basis?

    Tested by *capability*, not by type: the batched kernel reconstructs the
    design from ``polynomial_terms(dim, order)``, so any basis whose terms are
    exactly that -- subclass or not -- is interchangeable with it, and any
    basis whose terms differ is not, however it is spelled. An ``isinstance``
    check gets this wrong in both directions.
    """

    order = getattr(basis, "order", None)
    if order is None:
        return False
    try:
        expected = polynomial_terms(dim, int(order))
    except (TypeError, ValueError):
        return False
    return tuple(basis.terms) == expected


def _batched_library_fallback(
    dx0: np.ndarray,
    dx1: np.ndarray,
    usable: np.ndarray,
    regression: LibraryDeformationRegression,
    k_capacity: int,
) -> dict[str, np.ndarray]:
    """Per-neighbourhood fits packed into the batched kernel's result shape.

    For a custom basis, an intercept term, or a callable/precomputed weight
    vector, the batched kernel does not apply -- but the caller should not
    have to know that. This runs the reference class and returns the same
    dictionary, so the two paths are interchangeable at the call site.
    """

    n, k, dim = dx0.shape
    n_terms = len(regression.basis.terms)
    out = {
        "F": np.full((n, dim, dim), np.nan),
        "valid": np.zeros(n, dtype=bool),
        "residual": np.full(n, np.nan),
        "normalized_residual": np.full(n, np.nan),
        "condition": np.full(n, np.nan),
        "length_scale": np.full(n, np.nan),
        "effective_dof": np.full(n, np.nan),
        "effective_sample_size": np.zeros(n),
        "neighbor_count": usable.sum(axis=1).astype(float),
        "F_variance": np.full((n, dim, dim), np.nan),
        "coefficients": np.full((n, n_terms, dim), np.nan),
        "residual_vectors": np.full((n, k, dim), np.nan),
    }
    for particle_idx in range(n):
        columns = np.where(usable[particle_idx])[0]
        if columns.size == 0:
            continue
        local = regression(
            dx0[particle_idx, columns].T, dx1[particle_idx, columns].T
        )
        out["condition"][particle_idx] = local.condition_number
        out["length_scale"][particle_idx] = local.length_scale
        if local.neighbor_count is not None:
            out["effective_sample_size"][particle_idx] = local.neighbor_count
        if local.effective_dof is not None:
            out["effective_dof"][particle_idx] = local.effective_dof
        if not local.valid:
            continue
        out["valid"][particle_idx] = True
        out["F"][particle_idx] = local.F
        out["coefficients"][particle_idx] = np.asarray(local.coefficients).T
        out["residual"][particle_idx] = float(local.rms_residual)
        out["normalized_residual"][particle_idx] = float(local.normalized_residual)
        if local.F_variance is not None:
            out["F_variance"][particle_idx] = local.F_variance
        if local.residual_vectors is not None:
            out["residual_vectors"][particle_idx, columns] = local.residual_vectors
    return out


def _train_validation_indices(
    n_neighbors: int,
    validation_fraction: float,
    random_state: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    all_idx = np.arange(n_neighbors)
    if n_neighbors <= 1 or validation_fraction <= 0.0:
        return all_idx, all_idx
    validation_count = int(round(validation_fraction * n_neighbors))
    validation_count = min(max(1, validation_count), n_neighbors - 1)
    rng = np.random.default_rng(random_state)
    permuted = rng.permutation(n_neighbors)
    validation = np.sort(permuted[:validation_count])
    train = np.sort(permuted[validation_count:])
    return train, validation


def _candidate_validation_score(
    local: LocalLibraryDeformationResult,
    validation_x0: np.ndarray,
    validation_x1: np.ndarray,
) -> float:
    """Held-out RMS prediction error of a fitted candidate.

    The fitted model evaluates itself through
    :meth:`LocalLibraryDeformationResult.predict`, so this no longer has to
    re-derive the basis or the anchored cross-kernel -- and cannot drift from
    the estimator it is scoring.
    """

    if validation_x0.shape[1] == 0:
        return float(local.rms_residual or 0.0)
    try:
        predicted = local.predict(validation_x0.T).T
    except ValueError:
        return math.inf
    if predicted.shape != validation_x1.shape:
        return math.inf
    residual = validation_x1 - predicted
    if not np.all(np.isfinite(residual)):
        return math.inf
    return float(np.sqrt(np.mean(np.sum(residual * residual, axis=0))))


def _terms_of_degree(dim: int, degree: int) -> list[tuple[int, ...]]:
    if dim == 1:
        return [(degree,)]
    terms = []
    for value in range(degree, -1, -1):
        for tail in _terms_of_degree(dim - 1, degree - value):
            terms.append((value, *tail))
    return terms


def _basis_has_second_derivative(basis: LocalBasis) -> bool:
    """Can this library estimate a Hessian at all?

    Decided by whether ``derivative(2)`` is actually non-zero, rather than by
    reading an ``order`` attribute when one happens to exist. A degree-1
    library has an identically-zero second derivative, so it has no Hessian
    *estimate* -- reporting a block of zeros would be indistinguishable from
    "measured zero curvature". The two probes disagreed for any basis without
    an ``order`` attribute, which meant otherwise-equivalent libraries
    returned ``None`` or zeros depending on how they were spelled.
    """

    try:
        second = basis.derivative(2)
    except (NotImplementedError, ValueError):
        return False
    return bool(np.any(np.asarray(second, dtype=float)))


def _compute_length_scale(X0: np.ndarray, mode: str | float) -> float:
    if isinstance(mode, (int, float)):
        return float(mode)
    if mode in {"rms", "whiten"}:
        # "whiten" rescales the cloud isotropically after the whitening
        # transform, so the residual scalar length is still the RMS radius.
        return float(np.sqrt(np.mean(np.sum(X0**2, axis=0))))
    if mode == "max":
        return float(np.max(np.linalg.norm(X0, axis=0)))
    if mode in {"none", "unit"}:
        return 1.0
    raise ValueError(f"unsupported length_scale: {mode!r}")


def _whitening_transform(
    X0: np.ndarray,
    condition_threshold: float = 1.0e6,
) -> np.ndarray | None:
    r"""Mahalanobis whitening :math:`W = \Sigma^{-1/2}` for a neighbourhood.

    A single scalar ``h`` assumes the neighbourhood is isotropic. Real sparse
    clouds are not: near a domain edge, a data gap or a coherent-structure
    boundary they are elongated. Whitening by the neighbourhood's own second
    moment makes the scaled cloud isotropic before the library sees it.

    **What this actually buys, measured.** A complete polynomial library is
    affine-equivariant -- its span is closed under any invertible linear
    change of variables -- so for an unweighted, unregularized fit whitening
    provably cannot change the answer, and does not:

    ==========  ==============  ==============  ==============
    aspect      plain gain      +ridge gain     +weights gain
    ==========  ==============  ==============  ==============
    1           1.00x           1.00x           0.99x
    10          1.00x           1.07x           0.73x
    30          1.00x           1.55x           0.67x
    ==========  ==============  ==============  ==============

    What it does buy in every case is *conditioning*: on a 30:1 cloud the
    design condition number falls from ~1.1e3 to ~2.7, which is what decides
    whether the fit is accepted at all. So this is a validity device, not an
    accuracy device.

    It helps a *regularized* fit (the ridge penalty lives in scaled
    coordinates, so an anisotropic scaling makes it an anisotropic penalty),
    and it **hurts** a *kernel-weighted* fit -- isotropic weights on an
    elongated cloud preferentially keep the neighbours along the short axis,
    which is a smaller effective neighbourhood and therefore less biased.
    Whitening throws that away. Do not combine ``"whiten"`` with weighting
    expecting an improvement.

    ``None`` when the second moment is too ill-conditioned to invert -- a
    genuinely degenerate (near-collinear) neighbourhood, which the rank gate
    would reject anyway.
    """

    points = np.asarray(X0, dtype=float)
    dim = points.shape[0]
    covariance = (points @ points.T) / max(points.shape[1], 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    largest = float(eigenvalues[-1])
    if not np.isfinite(largest) or largest <= 0.0:
        return None
    if float(eigenvalues[0]) <= largest / condition_threshold:
        return None
    inverse_sqrt = eigenvectors @ np.diag(eigenvalues**-0.5) @ eigenvectors.T
    # Normalize so the transform is a pure *reshaping*: the whitened cloud has
    # the same RMS radius as the original, leaving `h` to carry the scale and
    # keeping `bandwidth` comparable with the isotropic case.
    whitened = inverse_sqrt @ points
    scale = float(np.sqrt(np.mean(np.sum(whitened**2, axis=0))))
    original = float(np.sqrt(np.mean(np.sum(points**2, axis=0))))
    if scale <= 0.0 or not np.isfinite(scale):
        return None
    del dim
    return inverse_sqrt * (original / scale)


def _solve_weighted_ridge(
    design: np.ndarray,
    target: np.ndarray,
    regularization: float,
    penalty: np.ndarray | None = None,
) -> np.ndarray:
    """Solve ``min ||design @ B^T - target||^2 + gamma ||Gamma B^T||^2``.

    ``penalty`` is the diagonal of ``Gamma``; ``None`` means the identity,
    i.e. plain ridge.
    """

    if regularization < 0:
        raise ValueError("regularization must be non-negative")
    if regularization > 0:
        n_terms = design.shape[1]
        gamma = (
            np.eye(n_terms)
            if penalty is None
            else np.diag(np.asarray(penalty, dtype=float))
        )
        design = np.vstack([design, math.sqrt(regularization) * gamma])
        target = np.vstack([target, np.zeros((n_terms, target.shape[1]), dtype=float)])
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    return solution


def _extract_first_derivative(
    coefficients: np.ndarray,
    basis: LocalBasis,
    h: float,
    dim: int,
) -> np.ndarray:
    d1 = basis.derivative(1)
    if d1.shape != (dim, coefficients.shape[1]):
        raise ValueError("basis.derivative(1) returned an unexpected shape")
    return coefficients @ d1.T / h


def _extract_second_derivative(
    coefficients: np.ndarray,
    basis: LocalBasis,
    h: float,
    dim: int,
) -> np.ndarray:
    d2 = basis.derivative(2)
    if d2.shape != (dim, dim, coefficients.shape[1]):
        raise ValueError("basis.derivative(2) returned an unexpected shape")
    return np.tensordot(coefficients, d2, axes=([1], [2])) / (h**2)


@dataclass(frozen=True)
class _AnchoredGPUncertainty:
    prediction_variance: np.ndarray
    F_variance: np.ndarray
    hessian_variance: np.ndarray | None

    def is_finite(self) -> bool:
        return (
            np.all(np.isfinite(self.prediction_variance))
            and np.all(np.isfinite(self.F_variance))
            and (
                self.hessian_variance is None
                or np.all(np.isfinite(self.hessian_variance))
            )
        )


def _anchored_gp_uncertainty(
    centers: np.ndarray,
    K0: np.ndarray,
    K_reg: np.ndarray,
    *,
    observation_transform: np.ndarray | None = None,
    dim: int,
    h: float,
    kernel_length_scale: float,
    signal_variance: float,
    compute_hessian: bool,
) -> _AnchoredGPUncertainty:
    """Posterior latent variances for anchored RBF GP predictions and derivatives.

    ``observation_transform`` is :math:`W^{1/2}`.  The observed process is
    therefore ``W^(1/2) f`` with covariance ``W^(1/2) K0 W^(1/2)``; taking it
    as the identity recovers the ordinary independent-observation formula.
    """

    transform = (
        np.eye(K0.shape[0], dtype=float)
        if observation_transform is None
        else np.asarray(observation_transform, dtype=float)
    )
    if transform.shape != K0.shape:
        raise ValueError("observation_transform must have the kernel's square shape")

    observed_cross = K0 @ transform
    projected_kernel = np.linalg.solve(K_reg, transform @ K0.T)
    prediction_variance = np.diag(K0) - np.einsum(
        "ij,ji->i",
        observed_cross,
        projected_kernel,
    )
    prediction_variance = _clip_variance(prediction_variance)

    d1 = _anchored_rbf_d1_at_zero(
        centers,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    d1_prior = _anchored_rbf_d1_prior_cov_at_zero(
        dim,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    d1_observed = d1 @ transform
    d1_projected = np.linalg.solve(K_reg, transform @ d1.T)
    d1_cov = d1_prior - d1_observed @ d1_projected
    d1_variance = _clip_variance(np.diag(d1_cov)) / (h**2)
    F_variance = np.broadcast_to(d1_variance[None, :], (dim, dim)).copy()

    hessian_variance = None
    if compute_hessian:
        d2 = _anchored_rbf_d2_at_zero(
            centers,
            kernel_length_scale=kernel_length_scale,
            signal_variance=signal_variance,
        )
        d2_flat = d2.reshape(dim * dim, centers.shape[0])
        d2_prior = _anchored_rbf_d2_prior_cov_at_zero(
            dim,
            kernel_length_scale=kernel_length_scale,
            signal_variance=signal_variance,
        ).reshape(dim * dim, dim * dim)
        d2_observed = d2_flat @ transform
        d2_projected = np.linalg.solve(K_reg, transform @ d2_flat.T)
        d2_cov = d2_prior - d2_observed @ d2_projected
        d2_variance = _clip_variance(np.diag(d2_cov)).reshape(dim, dim) / (h**4)
        hessian_variance = np.broadcast_to(
            d2_variance[None, :, :],
            (dim, dim, dim),
        ).copy()

    return _AnchoredGPUncertainty(
        prediction_variance=prediction_variance,
        F_variance=F_variance,
        hessian_variance=hessian_variance,
    )


def _clip_variance(values: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(values, dtype=float), 0.0)


def _anchored_rbf_kernel(
    x: np.ndarray,
    y: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    k_xy = _rbf_kernel(
        x,
        y,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    zero_x = np.zeros((1, x.shape[1]), dtype=float)
    zero_y = np.zeros((1, y.shape[1]), dtype=float)
    k_x0 = _rbf_kernel(
        x,
        zero_x,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    k_0y = _rbf_kernel(
        zero_y,
        y,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    return k_xy - k_x0 - k_0y + signal_variance


def _rbf_kernel(
    x: np.ndarray,
    y: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    sq_dist = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2)
    return signal_variance * np.exp(-sq_dist / (2.0 * kernel_length_scale**2))


def _anchored_rbf_d1_at_zero(
    centers: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    k0c = _rbf_at_zero(
        centers,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    return centers.T * k0c[None, :] / (kernel_length_scale**2)


def _anchored_rbf_d2_at_zero(
    centers: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    n_centers, dim = centers.shape
    k0c = _rbf_at_zero(
        centers,
        kernel_length_scale=kernel_length_scale,
        signal_variance=signal_variance,
    )
    eye = np.eye(dim, dtype=float)
    d2 = np.empty((dim, dim, n_centers), dtype=float)
    sigma2 = kernel_length_scale**2
    sigma4 = sigma2**2
    for center_idx, center in enumerate(centers):
        d2[:, :, center_idx] = (
            k0c[center_idx] * (np.outer(center, center) / sigma4 - eye / sigma2)
            + signal_variance * eye / sigma2
        )
    return d2


def _anchored_rbf_d1_prior_cov_at_zero(
    dim: int,
    *,
    kernel_length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    return signal_variance * np.eye(dim, dtype=float) / (kernel_length_scale**2)


def _anchored_rbf_d2_prior_cov_at_zero(
    dim: int,
    *,
    kernel_length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    prior = np.empty((dim, dim, dim, dim), dtype=float)
    scale = signal_variance / (kernel_length_scale**4)
    for a in range(dim):
        for b in range(dim):
            for c in range(dim):
                for d in range(dim):
                    prior[a, b, c, d] = scale * (
                        float(a == b and c == d)
                        + float(a == c and b == d)
                        + float(a == d and b == c)
                    )
    return prior


def _rbf_at_zero(
    centers: np.ndarray,
    *,
    kernel_length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    sq_norm = np.sum(centers**2, axis=1)
    return signal_variance * np.exp(-sq_norm / (2.0 * kernel_length_scale**2))


def _empty_distribution(n_particles: int, n_intervals: int) -> dict[str, np.ndarray]:
    return {
        "count": np.zeros((n_particles, n_intervals), dtype=int),
        "mean": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "median": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "q05": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "q25": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "q75": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "q95": np.full((n_particles, n_intervals), np.nan, dtype=float),
        "max": np.full((n_particles, n_intervals), np.nan, dtype=float),
    }


def _fill_distribution(
    dist: dict[str, np.ndarray],
    particle_idx: int,
    interval_idx: int,
    norms: np.ndarray,
) -> None:
    if norms.size == 0:
        return
    dist["count"][particle_idx, interval_idx] = norms.size
    dist["mean"][particle_idx, interval_idx] = float(np.mean(norms))
    dist["median"][particle_idx, interval_idx] = float(np.median(norms))
    q05, q25, q75, q95 = np.quantile(norms, [0.05, 0.25, 0.75, 0.95])
    dist["q05"][particle_idx, interval_idx] = float(q05)
    dist["q25"][particle_idx, interval_idx] = float(q25)
    dist["q75"][particle_idx, interval_idx] = float(q75)
    dist["q95"][particle_idx, interval_idx] = float(q95)
    dist["max"][particle_idx, interval_idx] = float(np.max(norms))
