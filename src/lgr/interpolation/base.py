"""
Abstract base class for scattered-to-grid interpolation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class Interpolator(ABC):
    """Strategy interface for interpolating scattered data onto a regular grid.

    Subclasses implement :meth:`__call__` to perform the actual
    interpolation.

    Examples
    --------
    Subclass contract::

        class MyInterp(Interpolator):
            @property
            def name(self) -> str:
                return "my_interp"

            def __call__(self, positions, values, grid_vectors, mask=None):
                ...  # return nd-array on the grid
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this interpolation strategy."""
        ...

    @abstractmethod
    def __call__(
        self,
        positions: np.ndarray,
        values: np.ndarray,
        grid_vectors: Sequence[np.ndarray],
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Interpolate scattered data onto a structured grid.

        Parameters
        ----------
        positions : np.ndarray
            Scattered sample positions, shape ``(N, d)`` where *N* is
            the number of data points and *d* is the spatial dimension.
        values : np.ndarray
            Scalar values at each position, shape ``(N,)``.
        grid_vectors : sequence of np.ndarray
            One 1-D array per spatial dimension defining the output grid
            (e.g. ``[xvec, yvec]`` for 2-D).
        mask : np.ndarray or None
            Boolean mask applied to the output grid.  ``True`` entries
            are set to ``NaN``.

        Returns
        -------
        np.ndarray
            Interpolated field on the grid.
        """
        ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
