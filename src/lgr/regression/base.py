"""
Abstract base class for regression kernels used in Jacobian estimation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from lgr.regression.weights import validate_psd_weight_matrix


def solve_weighted_ridge(
    X0: np.ndarray,
    X1: np.ndarray,
    weights: np.ndarray,
    regularization: float = 0.0,
) -> np.ndarray:
    r"""Closed-form PSD-weighted ridge solution for ``X1 ≈ F X0``.

    .. math::

        \hat{F} = X_1 W X_0^\top \bigl(X_0 W X_0^\top + \lambda M I_d\bigr)^{-1}.

    ``weights`` may be the established per-neighbour vector (interpreted as
    ``W = diag(w)``) or a finite symmetric positive-semidefinite matrix of
    shape ``(n_neighbours, n_neighbours)``.  A diagonal matrix is therefore
    exactly the legacy vector case.  Vectors are the kernel weights
    themselves -- ``diag(w)``, not ``diag(w)²``.  Every kernel in this subpackage used to build
    ``K = diag(φ)²``, which meant ``EpanechnikovRegression`` actually applied
    the *biweight* kernel and ``GaussianKernelRegression(sigma=σ)`` had an
    effective bandwidth of ``σ/√2``.  The weight is now the named kernel, so a
    reported bandwidth is the bandwidth that was used.

    The ridge scales with the neighbour count *M* so that ``regularization``
    means the same thing regardless of how many neighbours are supplied.
    """

    d, M = X0.shape
    supplied = np.asarray(weights, dtype=float)
    if supplied.shape == (M,):
        if not np.all(np.isfinite(supplied)) or np.any(supplied < 0.0):
            raise ValueError("per-neighbour weights must be finite and non-negative")
        if np.all(supplied <= 0.0):
            # Preserve the historic fallback used by compact-support kernels.
            supplied = np.ones(M, dtype=float)
        W = np.diag(supplied)
    elif supplied.shape == (M, M):
        W = validate_psd_weight_matrix(supplied)
        if np.trace(W) <= 0.0:
            # A zero matrix is PSD but contains no observations.  Match the
            # vector API's long-standing all-zero fallback rather than hand a
            # singular system to callers of the lightweight kernel classes.
            W = np.eye(M, dtype=float)
    else:
        raise ValueError(
            "weights must have shape (n_neighbours,) or "
            "(n_neighbours, n_neighbours)"
        )

    gram = X0 @ W @ X0.T
    if regularization > 0:
        gram = gram + regularization * M * np.eye(d)
    return X1 @ W @ X0.T @ np.linalg.inv(gram)


class RegressionKernel(ABC):
    """Strategy interface for estimating the flow-map Jacobian.

    Given displacement matrices *X₀* and *X₁* (both of shape ``(d, M)``
    where *d* is the spatial dimension and *M* is the number of neighbours),
    the kernel estimates the ``(d, d)`` deformation gradient *F* such that
    ``X₁ ≈ F @ X₀``.

    Subclasses must implement :meth:`__call__`.

    Examples
    --------
    Subclass contract::

        class MyKernel(RegressionKernel):
            @property
            def name(self) -> str:
                return "my_kernel"

            def __call__(self, X0, X1):
                ...  # return (d, d) array
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this kernel (e.g. ``"pseudoinverse"``)."""
        ...

    @abstractmethod
    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
        """Estimate the deformation gradient *F* from displacements.

        Parameters
        ----------
        X0 : np.ndarray
            Relative neighbour positions at *t₀*, shape ``(d, M)``.
        X1 : np.ndarray
            Relative neighbour positions at *t₁*, shape ``(d, M)``.

        Returns
        -------
        np.ndarray
            Estimated deformation gradient, shape ``(d, d)``.
        """
        ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
