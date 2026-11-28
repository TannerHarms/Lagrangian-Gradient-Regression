"""
Abstract base class for ocean data sources.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from lgr.core.particle import Particle


class OceanDataSource(ABC):
    """Interface for acquiring Lagrangian or Eulerian ocean data.

    Concrete subclasses either return a list of :class:`~lgr.core.particle.Particle`
    objects (for drifter data) or expose a velocity-field interface suitable
    for trajectory integration.
    """

    @abstractmethod
    def fetch(self, **kwargs: Any) -> Any:
        """Fetch data from the source.

        Returns
        -------
        Any
            Subclass-specific data container.
        """
        ...

    def to_particles(self, **kwargs: Any) -> Sequence[Particle]:
        """Convert fetched data to ``Particle`` objects.

        Not all sources need to implement this (e.g. gridded velocity
        fields have no intrinsic particles).

        Raises
        ------
        NotImplementedError
            If the source does not support particle conversion.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support to_particles()."
        )
