"""
Radial Basis Function (RBF) interpolation wrapper.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.interpolate import RBFInterpolator as _ScipyRBF
from scipy.spatial import cKDTree

from lgr.interpolation.base import Interpolator

# Kernels that require an explicit ``epsilon`` shape parameter.
_EPSILON_KERNELS = frozenset({
    "multiquadric",
    "inverse_multiquadric",
    "inverse_quadratic",
    "gaussian",
})


class RBFInterpolator(Interpolator):
    """Interpolate using :class:`scipy.interpolate.RBFInterpolator`.

    Parameters
    ----------
    kernel : str
        RBF kernel type (default ``"multiquadric"``).  See SciPy docs
        for the full list of supported kernels.
    epsilon : float or None
        Shape parameter for kernels that require one (``multiquadric``,
        ``inverse_multiquadric``, ``inverse_quadratic``, ``gaussian``).
        If *None* (the default), an appropriate value is estimated
        automatically from the mean nearest-neighbour distance.
    **rbf_kwargs
        Additional keyword arguments passed to
        :class:`scipy.interpolate.RBFInterpolator`.

    Examples
    --------
    >>> import numpy as np
    >>> from lgr.interpolation import RBFInterpolator
    >>> interp = RBFInterpolator(kernel="thin_plate_spline")
    >>> pos = np.random.rand(50, 2)
    >>> vals = np.sin(pos[:, 0])
    >>> field = interp(pos, vals, [np.linspace(0, 1, 20)] * 2)
    >>> field.shape
    (20, 20)
    """

    def __init__(
        self,
        kernel: str = "multiquadric",
        epsilon: float | None = None,
        **rbf_kwargs,
    ) -> None:
        self._kernel = kernel
        self._epsilon = epsilon
        self._rbf_kwargs = rbf_kwargs

    @property
    def name(self) -> str:
        return "rbf"

    # ------------------------------------------------------------------
    @staticmethod
    def _auto_epsilon(positions: np.ndarray) -> float:
        """Estimate a shape parameter from mean nearest-neighbour distance."""
        tree = cKDTree(positions)
        dists, _ = tree.query(positions, k=2)  # k=2: self + nearest
        mean_nn = float(np.mean(dists[:, 1]))
        # Use the reciprocal so that the kernel "sees" the typical
        # inter-point spacing.  Clamp to a sane minimum.
        return max(1.0 / mean_nn, 1e-8) if mean_nn > 0 else 1.0

    def __call__(
        self,
        positions: np.ndarray,
        values: np.ndarray,
        grid_vectors: Sequence[np.ndarray],
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        grid = np.meshgrid(*grid_vectors, indexing="xy")
        grid_flat = np.column_stack([g.ravel() for g in grid])

        kwargs = dict(self._rbf_kwargs)

        # Supply epsilon automatically when the chosen kernel needs it and
        # the caller did not provide one.
        if self._kernel in _EPSILON_KERNELS:
            eps = self._epsilon if self._epsilon is not None else self._auto_epsilon(positions)
            kwargs.setdefault("epsilon", eps)

        rbf = _ScipyRBF(positions, values, kernel=self._kernel, **kwargs)
        z = rbf(grid_flat)
        Z = z.reshape(grid[0].shape)

        if mask is not None:
            Z[mask] = np.nan

        return Z

    def __repr__(self) -> str:
        return f"RBFInterpolator(kernel={self._kernel!r})"
