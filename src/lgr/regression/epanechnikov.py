"""
Epanechnikov-kernel-weighted regression for Jacobian estimation.

Uses the compact-support Epanechnikov kernel, which gives zero weight to
neighbours beyond bandwidth *h*.  This makes the estimator more robust to
distant outliers than the Gaussian kernel.
"""

from __future__ import annotations

import numpy as np

from lgr.regression.base import RegressionKernel, solve_weighted_ridge


class EpanechnikovRegression(RegressionKernel):
    r"""Epanechnikov-kernel-weighted least-squares Jacobian estimator.

    The kernel weight for the *j*-th neighbour is

    .. math::

        \varphi(r_j) = \max\!\bigl(0,\; 1 - (r_j / h)^2\bigr)

    where :math:`r_j = \|x_{0,j}\|` is the displacement magnitude and *h*
    is the bandwidth.  The weight matrix is ``K = diag(φ)``.

    .. versionchanged:: 0.2
       The weight used to be ``φ²``, i.e. ``(1 − u²)²`` — which is the
       **biweight** (bisquare) kernel, not Epanechnikov.  The class now
       applies the kernel it is named after.

    Parameters
    ----------
    bandwidth : float or None
        Support radius *h*.  If ``None`` (default) the bandwidth is set to
        ``max(‖X₀‖)`` so that all neighbours receive non-zero weight.
    regularization : float or None
        Tikhonov regularisation parameter *λ*.

    Examples
    --------
    >>> import numpy as np
    >>> from lgr.regression.epanechnikov import EpanechnikovRegression
    >>> kernel = EpanechnikovRegression(bandwidth=2.0)
    >>> F = kernel(np.random.randn(2, 15), np.random.randn(2, 15))
    >>> F.shape
    (2, 2)
    """

    def __init__(
        self,
        bandwidth: float | None = None,
        regularization: float | None = None,
    ) -> None:
        self._h = bandwidth
        self._lam = regularization if regularization is not None else 0.0

    @property
    def name(self) -> str:
        return "epanechnikov"

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
        # Determine bandwidth
        norms = np.linalg.norm(X0, axis=0)  # (M,)
        h = self._h
        if h is None:
            h = float(np.max(norms)) if np.max(norms) > 0 else 1.0

        # Epanechnikov kernel — compact support
        u = norms / h
        weights = np.maximum(0.0, 1.0 - u ** 2)  # (M,)
        # `solve_weighted_ridge` falls back to uniform weights when every
        # neighbour lies outside the support.
        return solve_weighted_ridge(X0, X1, weights, self._lam)

    def __repr__(self) -> str:
        return (
            f"EpanechnikovRegression(bandwidth={self._h!r}, "
            f"regularization={self._lam!r})"
        )
