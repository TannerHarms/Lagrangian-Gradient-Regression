"""
Scipy ``griddata`` wrapper for scattered-to-grid interpolation.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.interpolate import griddata

from lgr.interpolation.base import Interpolator


class GridDataInterpolator(Interpolator):
    """Interpolate using :func:`scipy.interpolate.griddata`.

    Parameters
    ----------
    method : str
        Interpolation method: ``"nearest"``, ``"linear"``, or ``"cubic"``
        (default ``"cubic"``).

    Examples
    --------
    >>> import numpy as np
    >>> from lgr.interpolation import GridDataInterpolator
    >>> interp = GridDataInterpolator(method="cubic")
    >>> pos = np.random.rand(50, 2)
    >>> vals = np.sin(pos[:, 0])
    >>> field = interp(pos, vals, [np.linspace(0, 1, 20)] * 2)
    >>> field.shape
    (20, 20)
    """

    def __init__(self, method: str = "cubic") -> None:
        self._method = method

    @property
    def name(self) -> str:
        return "griddata"

    def __call__(
        self,
        positions: np.ndarray,
        values: np.ndarray,
        grid_vectors: Sequence[np.ndarray],
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        grid = np.meshgrid(*grid_vectors, indexing="xy")
        grid_points = tuple(grid)

        Z = griddata(positions, values, grid_points, method=self._method)

        if mask is not None:
            Z[mask] = np.nan

        return Z

    def __repr__(self) -> str:
        return f"GridDataInterpolator(method={self._method!r})"
