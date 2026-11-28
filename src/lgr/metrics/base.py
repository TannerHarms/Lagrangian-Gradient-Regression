"""
Abstract base class for Lagrangian coherent structure metrics.

All LCS diagnostics (FTLE, LAVD, DRA, vorticity, …) implement this
interface so they can be discovered, registered, and composed generically.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


# Global metric registry — maps lowercase name → class
_METRIC_REGISTRY: dict[str, type[LagrangianMetric]] = {}


def register_metric(cls: type[LagrangianMetric]) -> type[LagrangianMetric]:
    """Class decorator that registers a metric in the global registry.

    Examples
    --------
    >>> @register_metric
    ... class MyMetric(LagrangianMetric):
    ...     name = "my_metric"
    ...     ...
    """
    _METRIC_REGISTRY[cls.name] = cls
    return cls


def get_metric(name: str) -> type[LagrangianMetric]:
    """Look up a registered metric class by name.

    Parameters
    ----------
    name : str
        Case-insensitive metric name as declared in ``LagrangianMetric.name``.

    Returns
    -------
    type[LagrangianMetric]

    Raises
    ------
    KeyError
        If *name* is not registered.
    """
    return _METRIC_REGISTRY[name.lower()]


def registered_metrics() -> list[str]:
    """Return a sorted list of all registered metric names."""
    return sorted(_METRIC_REGISTRY)


class LagrangianMetric(ABC):
    """Interface that every LCS diagnostic must implement.

    Attributes
    ----------
    name : str
        Short identifier (e.g. ``"ftle"``).  Must be unique among
        registered metrics.
    requires_2d : bool
        ``True`` if the metric is only valid for 2-D flows.
    """

    name: str = ""
    requires_2d: bool = False

    @abstractmethod
    def compute(
        self,
        df: pd.DataFrame,
        idx0: int,
        idx1: int,
        *,
        n_particles: int,
        d: int,
        **kwargs: Any,
    ) -> np.ndarray:
        """Compute the metric over the time window ``[idx0, idx1)``.

        Parameters
        ----------
        df : pd.DataFrame
            Time-oriented DataFrame with ``relF``, ``L``, etc.
        idx0, idx1 : int
            Start and end row indices of the time window.
        n_particles : int
            Total number of particles.
        d : int
            Spatial dimension.

        Returns
        -------
        np.ndarray
            Metric values, typically shape ``(n_particles, 1)``.
        """
        ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
