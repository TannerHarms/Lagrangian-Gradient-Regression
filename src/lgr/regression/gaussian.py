"""
Gaussian-kernel-weighted regression for Jacobian estimation.

Applies a radial Gaussian weighting to the neighbour displacements so that
closer neighbours contribute more to the regression.
"""

from __future__ import annotations

import numpy as np

from lgr.regression.base import RegressionKernel, solve_weighted_ridge


class GaussianKernelRegression(RegressionKernel):
    """Gaussian-kernel-weighted least-squares Jacobian estimator.

    The weight matrix is ``K = diag(φ(‖x₀ⱼ‖))`` with
    ``φ(r) = exp(−r² / 2σ²)``, so *σ* is the bandwidth that is actually
    applied.

    .. versionchanged:: 0.2
       The weight used to be ``φ²``, i.e. ``exp(−r²/σ²)``, giving an effective
       bandwidth of ``σ/√2``.  An undocumented ``+1e-5`` floor was also added
       to every weight.  Both are gone: results shift slightly, and a reported
       bandwidth is now the bandwidth that was used.

    Parameters
    ----------
    sigma : float or None
        Kernel bandwidth.  If ``None`` (default), σ is estimated from
        ``std(‖X₀‖)`` at call time.
    regularization : float or None
        Tikhonov regularisation parameter *λ*.  ``None`` or ``0`` means
        no regularisation (plain kernel-weighted inversion).

    Examples
    --------
    >>> import numpy as np
    >>> from lgr.regression import GaussianKernelRegression
    >>> kernel = GaussianKernelRegression(sigma=1.0, regularization=1e-6)
    >>> F = kernel(np.random.randn(2, 10), np.random.randn(2, 10))
    >>> F.shape
    (2, 2)
    """

    def __init__(
        self,
        sigma: float | None = None,
        regularization: float | None = None,
    ) -> None:
        self._sigma = sigma
        self._lam = regularization if regularization is not None else 0.0

    @property
    def name(self) -> str:
        return "gaussian"

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
        # Determine σ
        sigma = self._sigma
        if sigma is None:
            sigma = float(np.std(np.linalg.norm(X0, axis=0)))
            if sigma == 0:
                sigma = 1.0

        # Radial Gaussian weighting
        norms = np.linalg.norm(X0, axis=0)
        weights = np.exp(-(norms ** 2) / (2 * sigma ** 2))
        return solve_weighted_ridge(X0, X1, weights, self._lam)

    def __repr__(self) -> str:
        return (
            f"GaussianKernelRegression(sigma={self._sigma!r}, "
            f"regularization={self._lam!r})"
        )
