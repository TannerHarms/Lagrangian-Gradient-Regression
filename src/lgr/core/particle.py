"""
Particle data class for Lagrangian trajectory data.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


class Particle:
    """A single Lagrangian particle with time-stamped position (and optional velocity) history.

    Parameters
    ----------
    position : ArrayLike
        Position history, shape ``(n_times, d)`` where *d* is the spatial
        dimension.  A single snapshot ``(d,)`` is also accepted.
    time : ArrayLike
        Corresponding time stamps, shape ``(n_times,)``.
    index : int, optional
        Global particle identifier.  Defaults to ``-1`` (unassigned).
    velocity : ArrayLike or None, optional
        Velocity history with the same shape as *position*.  ``None`` if
        velocity is unavailable.

    Raises
    ------
    ValueError
        If *position* and *time* have incompatible leading dimensions, or if
        *velocity* is provided with the wrong shape.

    Examples
    --------
    >>> import numpy as np
    >>> from lgr.core.particle import Particle
    >>> p = Particle(position=[[0, 0], [1, 0.5]], time=[0.0, 0.1], index=0)
    >>> p.dim
    2
    >>> p.n_times
    2
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        position: ArrayLike,
        time: ArrayLike,
        index: int = -1,
        velocity: ArrayLike | None = None,
    ) -> None:
        self.index: int = int(index)

        pos = np.atleast_2d(np.asarray(position, dtype=np.float64))
        t = np.atleast_1d(np.asarray(time, dtype=np.float64)).ravel()

        if pos.shape[0] != t.shape[0]:
            raise ValueError(
                f"position has {pos.shape[0]} snapshots but time has "
                f"{t.shape[0]} entries."
            )

        self._position: np.ndarray = pos
        self._time: np.ndarray = t

        if velocity is not None:
            vel = np.atleast_2d(np.asarray(velocity, dtype=np.float64))
            if vel.shape != pos.shape:
                raise ValueError(
                    f"velocity shape {vel.shape} does not match position "
                    f"shape {pos.shape}."
                )
            self._velocity: np.ndarray | None = vel
        else:
            self._velocity = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def position(self) -> np.ndarray:
        """Position history, shape ``(n_times, d)``."""
        return self._position

    @property
    def time(self) -> np.ndarray:
        """Time stamps, shape ``(n_times,)``."""
        return self._time

    @property
    def velocity(self) -> np.ndarray | None:
        """Velocity history, shape ``(n_times, d)`` or ``None``."""
        return self._velocity

    @property
    def dim(self) -> int:
        """Spatial dimension *d*."""
        return self._position.shape[1]

    @property
    def n_times(self) -> int:
        """Number of recorded snapshots."""
        return self._position.shape[0]

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def update(
        self,
        position: ArrayLike,
        time: ArrayLike,
        velocity: ArrayLike | None = None,
    ) -> None:
        """Append new observations to the particle history.

        Parameters
        ----------
        position : ArrayLike
            New position(s), shape ``(n_new, d)`` or ``(d,)``.
        time : ArrayLike
            New time stamp(s), shape ``(n_new,)`` or scalar.
        velocity : ArrayLike or None, optional
            New velocity(ies) with the same shape as *position*.
        """
        pos_new = np.atleast_2d(np.asarray(position, dtype=np.float64))
        t_new = np.atleast_1d(np.asarray(time, dtype=np.float64)).ravel()

        if pos_new.shape[0] != t_new.shape[0]:
            raise ValueError(
                f"position has {pos_new.shape[0]} snapshots but time has "
                f"{t_new.shape[0]} entries."
            )
        if pos_new.shape[1] != self.dim:
            raise ValueError(
                f"New position dimension {pos_new.shape[1]} does not match "
                f"existing dimension {self.dim}."
            )

        self._position = np.concatenate([self._position, pos_new], axis=0)
        self._time = np.concatenate([self._time, t_new])

        if velocity is not None:
            vel_new = np.atleast_2d(np.asarray(velocity, dtype=np.float64))
            if vel_new.shape != pos_new.shape:
                raise ValueError(
                    f"velocity shape {vel_new.shape} does not match position "
                    f"shape {pos_new.shape}."
                )
            if self._velocity is not None:
                self._velocity = np.concatenate(
                    [self._velocity, vel_new], axis=0
                )
            else:
                # Back-fill with NaN for earlier times, then append
                fill = np.full_like(self._position[: -pos_new.shape[0]], np.nan)
                self._velocity = np.concatenate([fill, vel_new], axis=0)
        elif self._velocity is not None:
            # Existing velocity but no new velocity — pad with NaN
            fill = np.full_like(pos_new, np.nan)
            self._velocity = np.concatenate([self._velocity, fill], axis=0)

    # ------------------------------------------------------------------
    # Subsampling / resampling
    # ------------------------------------------------------------------

    def subsample(self, stride: int = 1) -> "Particle":
        """Return a new particle keeping every *stride*-th snapshot.

        This is useful when trajectory integration uses a fine time step
        for accuracy, but the LGR regression should operate on a coarser
        temporal spacing to reduce noise amplification in
        *L = (F − I) / Δt*.

        Parameters
        ----------
        stride : int
            Keep every *stride*-th point (1 = keep all).

        Returns
        -------
        Particle
            A new :class:`Particle` with the subsampled data.
        """
        if stride < 1:
            raise ValueError(f"stride must be ≥ 1, got {stride}")
        idx = np.arange(0, self.n_times, stride)
        # Always include the last point so the time window is preserved
        if idx[-1] != self.n_times - 1:
            idx = np.append(idx, self.n_times - 1)
        vel = self._velocity[idx] if self._velocity is not None else None
        return Particle(
            position=self._position[idx],
            time=self._time[idx],
            index=self.index,
            velocity=vel,
        )

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Particle(index={self.index}, dim={self.dim}, "
            f"n_times={self.n_times})"
        )

    def __len__(self) -> int:
        return self.n_times
