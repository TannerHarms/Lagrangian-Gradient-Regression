"""
Pseudoinverse regression — the simplest Jacobian estimator.

Solves ``X₁ = F X₀`` via the Moore–Penrose pseudoinverse:
``F = X₁ @ pinv(X₀)``.
"""

from __future__ import annotations

import numpy as np

from lgr.regression.base import RegressionKernel


class PseudoinverseRegression(RegressionKernel):
    """Estimate *F* with the unweighted pseudoinverse.

    Parameters
    ----------
    regularization : float or None
        Tikhonov regularisation parameter *λ*.  When ``None`` (default),
        ``numpy.linalg.pinv`` is used directly.  When a positive float,
        the closed-form ridge solution is used instead.

    Examples
    --------
    >>> import numpy as np
    >>> from lgr.regression import PseudoinverseRegression
    >>> kernel = PseudoinverseRegression()
    >>> F_true = np.array([[1.1, 0.2], [0.0, 0.9]])
    >>> X0 = np.random.randn(2, 20)
    >>> X1 = F_true @ X0
    >>> F_est = kernel(X0, X1)
    >>> np.allclose(F_est, F_true, atol=1e-10)
    True
    """

    def __init__(self, regularization: float | None = None) -> None:
        self._lam = regularization

    @property
    def name(self) -> str:
        return "pseudoinverse"

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
        if self._lam is None or self._lam == 0:
            return X1 @ np.linalg.pinv(X0)

        d, M = X0.shape
        I_d = np.eye(d)
        return (X1 @ X0.T) @ np.linalg.inv(X0 @ X0.T + self._lam * M * I_d)

    def __repr__(self) -> str:
        return f"PseudoinverseRegression(regularization={self._lam!r})"
