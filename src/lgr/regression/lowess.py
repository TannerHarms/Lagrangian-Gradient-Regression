"""
LOWESS-style adaptive-bandwidth regression for Jacobian estimation.

Uses a tricube weighting function whose bandwidth adapts to the local
neighbourhood density — specifically, *h* equals the distance to the
farthest neighbour.  This is the weighting scheme behind Cleveland's
LOWESS / LOESS smoother.
"""

from __future__ import annotations

import numpy as np

from lgr.regression.base import RegressionKernel, solve_weighted_ridge


class LOWESSRegression(RegressionKernel):
    r"""Locally-weighted least-squares (LOWESS) Jacobian estimator.

    The adaptive bandwidth is ``h = max(‖X₀‖)``, i.e. the distance to the
    most remote neighbour in the KNN set.  Each neighbour receives a tricube
    weight:

    .. math::

        \varphi(r) = \begin{cases}
            (1 - (r / h)^3)^3 & r < h \\
            0                  & r \ge h
        \end{cases}

    This gives smoothly decaying weights with compact support while being
    more robust to distant neighbours than a Gaussian kernel.  The weight
    matrix is ``K = diag(φ)``.

    .. versionchanged:: 0.2
       The weight used to be ``φ²`` (tricube *squared*), which is not the
       LOWESS kernel.  The class now applies the tricube itself.

    Parameters
    ----------
    regularization : float or None
        Tikhonov regularisation parameter *λ*.

    Notes
    -----
    Because the bandwidth is always set to the farthest neighbour, *all*
    neighbours receive positive weight (the tricube vanishes only at
    ``r = h``, which is the single farthest point).  For most practical
    KNN configurations this means every neighbour contributes.

    Examples
    --------
    >>> import numpy as np
    >>> from lgr.regression.lowess import LOWESSRegression
    >>> kernel = LOWESSRegression()
    >>> F = kernel(np.random.randn(2, 15), np.random.randn(2, 15))
    >>> F.shape
    (2, 2)
    """

    def __init__(self, regularization: float | None = None) -> None:
        self._lam = regularization if regularization is not None else 0.0

    @property
    def name(self) -> str:
        return "lowess"

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X0, axis=0)  # (M,)

        # Adaptive bandwidth = distance to farthest neighbor
        h = float(np.max(norms))
        if h == 0:
            h = 1.0

        # Tricube weight
        u = np.clip(norms / h, 0.0, 1.0)  # (M,)
        weights = (1.0 - u ** 3) ** 3
        # The farthest neighbour sits exactly at u = 1 and so carries zero
        # weight; a floor keeps the effective sample size at M rather than
        # M - 1 without perturbing the kernel anywhere else.
        weights = np.maximum(weights, 1e-10)
        return solve_weighted_ridge(X0, X1, weights, self._lam)

    def __repr__(self) -> str:
        return f"LOWESSRegression(regularization={self._lam!r})"
