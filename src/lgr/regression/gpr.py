"""
Gaussian Process Regression (GPR) kernel for Jacobian estimation.

Returns both a point estimate *F* and a posterior covariance that
quantifies uncertainty in the estimated deformation gradient.  The
posterior covariance is essential for the regression-residual uncertainty
propagation pipeline (:mod:`lgr.metrics.uncertainty`).
"""

from __future__ import annotations

import numpy as np

from lgr.regression.base import RegressionKernel


class GPRegression(RegressionKernel):
    r"""Gaussian-process Jacobian estimator with posterior uncertainty.

    Models each row of the mapping :math:`X_1 = F\,X_0 + \varepsilon` as
    an independent Gaussian process with a squared-exponential (RBF)
    covariance.

    The posterior mean coincides with the kernel-weighted ridge regression:

    .. math::

        \hat{F} = X_1\,K\,X_0^\top\,B^{-1},
        \qquad
        B = X_0\,K\,X_0^\top + \sigma_n^2 M\,I_d

    where :math:`K_{jj'} = \sigma_f^2 \exp\bigl(-\|x_{0,j} - x_{0,j'}\|^2 /
    (2\ell^2)\bigr)` is the RBF covariance, :math:`\sigma_n^2` is the
    observation noise variance and *M* is the neighbour count (so the ridge
    scales with the amount of data, matching the other kernels in this
    subpackage).

    The posterior covariance of one row is the weighted-least-squares
    sandwich

    .. math::

        \Sigma_{\text{row}}
        = \sigma_n^2\,B^{-1}\bigl(X_0\,K^2\,X_0^\top\bigr)B^{-1},

    which reduces to :math:`\sigma_n^2 (X_0X_0^\top)^{-1}` for unweighted,
    unregularized fits.  The covariance of ``vec(F)`` (the *d²*-vector
    obtained by stacking the **rows** of *F*, i.e. ``F.ravel(order="C")``) is
    :math:`I_d \otimes \Sigma_{\text{row}}` and is stored in
    :attr:`posterior_covariance` after each call.  This matches the ordering
    expected by :func:`lgr.metrics.uncertainty.ftle_uncertainty`.

    Parameters
    ----------
    length_scale : float or None
        RBF length scale *ℓ*.  ``None`` → estimated from data.
    signal_variance : float
        Prior signal variance :math:`\sigma_f^2`.
    noise_variance : float
        Observation noise variance :math:`\sigma_n^2`.

    Attributes
    ----------
    posterior_covariance : np.ndarray or None
        Shape ``(d*d, d*d)`` covariance matrix for ``vec(F)`` after the
        most recent call.  ``None`` before the first call.

    Examples
    --------
    >>> import numpy as np
    >>> from lgr.regression.gpr import GPRegression
    >>> gpr = GPRegression(length_scale=1.0, noise_variance=1e-4)
    >>> F = gpr(np.random.randn(2, 12), np.random.randn(2, 12))
    >>> F.shape
    (2, 2)
    >>> gpr.posterior_covariance.shape
    (4, 4)
    """

    def __init__(
        self,
        length_scale: float | None = None,
        signal_variance: float = 1.0,
        noise_variance: float = 1e-4,
    ) -> None:
        self._length_scale = length_scale
        self._signal_var = signal_variance
        self._noise_var = noise_variance
        self.posterior_covariance: np.ndarray | None = None

    @property
    def name(self) -> str:
        return "gpr"

    # ------------------------------------------------------------------
    # Core GPR computation
    # ------------------------------------------------------------------

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
        d, M = X0.shape

        # Length scale — auto-estimate from inter-point spread
        ell = self._length_scale
        if ell is None:
            ell = float(np.std(np.linalg.norm(X0, axis=0)))
            if ell == 0:
                ell = 1.0

        # RBF covariance between observations  K  (M, M)
        # K_ij = σ_f² exp(-||x_i - x_j||² / (2 ℓ²))
        diffs = X0[:, :, None] - X0[:, None, :]  # (d, M, M)
        sq_dists = np.sum(diffs ** 2, axis=0)     # (M, M)
        K = self._signal_var * np.exp(-sq_dists / (2.0 * ell ** 2))

        # Kernel-weighted ridge regression:
        #   F = X1 K X0^T (X0 K X0^T + σ_n² I)^{-1}
        I_d = np.eye(d)
        A = X0 @ K @ X0.T  # (d, d)
        B = A + self._noise_var * M * I_d

        try:
            L_chol = np.linalg.cholesky(B)
            # Solve B^{-1} via Cholesky
            B_inv = np.linalg.solve(L_chol.T,
                                    np.linalg.solve(L_chol, I_d))
        except np.linalg.LinAlgError:
            B_inv = np.linalg.pinv(B)

        F_hat = (X1 @ K @ X0.T) @ B_inv

        # ----------------------------------------------------------
        # Posterior covariance of vec(F)
        # ----------------------------------------------------------
        # Row m of F is  f_m = B^{-1} X0 K x1_m  with  B = X0 K X0^T + σ_n² M I.
        # For x1_m = X0^T f_m + ε,  Cov(ε) = σ_n² I_M, that gives the sandwich
        #
        #   Σ_row = σ_n² B^{-1} (X0 K² X0^T) B^{-1}
        #
        # which collapses to the familiar σ_n² (X0 X0^T)^{-1} only when K = I
        # and the ridge vanishes. Using σ_n² B^{-1} for a genuinely weighted
        # kernel understates the covariance along the directions the weights
        # suppress -- and every kernel in `lgr.regression` is weighted, so the
        # unweighted form was wrong for all of them.
        meat = X0 @ (K @ K) @ X0.T
        Sigma_row = self._noise_var * (B_inv @ meat @ B_inv)
        # Symmetrize against round-off so downstream eigen/Cholesky work.
        Sigma_row = 0.5 * (Sigma_row + Sigma_row.T)
        # Rows share the weights and have independent noise, so they are
        # uncorrelated: Cov(vec_row(F)) = I_d ⊗ Σ_row. The row-major ordering
        # matches `lgr.metrics.uncertainty.ftle_uncertainty`.
        self.posterior_covariance = np.kron(np.eye(d), Sigma_row)

        return F_hat

    def __repr__(self) -> str:
        return (
            f"GPRegression(length_scale={self._length_scale!r}, "
            f"signal_variance={self._signal_var!r}, "
            f"noise_variance={self._noise_var!r})"
        )
