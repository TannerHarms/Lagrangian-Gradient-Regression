"""
Abstract base class for analytical flow definitions.

Subclasses provide a velocity field (and optionally its spatial gradient)
and inherit a generic trajectory integrator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
import os

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp


class FlowBase(ABC):
    """Interface for analytical (or semi-analytical) flow models.

    Subclasses must implement :meth:`velocity`.  Optionally they can also
    implement :meth:`gradient` to supply the analytical velocity-gradient
    tensor, which is useful for reference FTLE computations.

    Parameters
    ----------
    parameters : dict, optional
        Flow-specific parameters (e.g. amplitude, frequency).
    """

    def __init__(self, parameters: dict[str, Any] | None = None) -> None:
        self._parameters: dict[str, Any] = parameters or {}

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable flow name (e.g. ``"double_gyre"``)."""
        ...

    @property
    @abstractmethod
    def dim(self) -> int:
        """Spatial dimension of the flow."""
        ...

    @abstractmethod
    def velocity(self, state: np.ndarray, t: float) -> np.ndarray:
        """Evaluate the velocity field.

        Parameters
        ----------
        state : np.ndarray
            Position vector, shape ``(d,)``.
        t : float
            Time.

        Returns
        -------
        np.ndarray
            Velocity vector, shape ``(d,)``.
        """
        ...

    # ------------------------------------------------------------------
    # Optional: analytical velocity gradient
    # ------------------------------------------------------------------

    def gradient(self, state: np.ndarray, t: float) -> np.ndarray:
        """Evaluate the velocity-gradient tensor ∇v.

        Parameters
        ----------
        state : np.ndarray
            Position vector, shape ``(d,)``.
        t : float
            Time.

        Returns
        -------
        np.ndarray
            Velocity gradient, shape ``(d, d)``.

        Raises
        ------
        NotImplementedError
            If the subclass does not provide an analytical gradient.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not provide an analytical gradient."
        )

    @property
    def has_gradient(self) -> bool:
        """Whether this flow provides an analytical velocity gradient."""
        return type(self).gradient is not FlowBase.gradient

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def parameters(self) -> dict[str, Any]:
        """Flow parameters."""
        return self._parameters

    @property
    def domain(self) -> dict[str, Any] | None:
        """Spatial domain metadata (override in subclass if applicable)."""
        return None

    # ------------------------------------------------------------------
    # Trajectory integration
    # ------------------------------------------------------------------

    def integrate_trajectories(
        self,
        initial_conditions: ArrayLike,
        time_vector: ArrayLike,
        method: str = "RK45",
        n_jobs: int = -1,
        wrap_periodic: bool = False,
        **solve_ivp_kwargs: Any,
    ) -> np.ndarray:
        """Integrate trajectories from initial conditions.

        Uses :func:`scipy.integrate.solve_ivp` with dense output to
        evaluate the solution at every requested time.  Particle
        integrations are independent and run in parallel by default
        using a thread pool (scipy releases the GIL during integration).

        Parameters
        ----------
        initial_conditions : ArrayLike
            Array of shape ``(n_particles, d)`` with one row per particle.
        time_vector : ArrayLike
            1-D array of output times, shape ``(n_times,)``.
        method : str
            Integration method (any accepted by ``solve_ivp``).
        n_jobs : int
            Number of parallel threads.  ``-1`` (default) uses all
            logical CPUs.  ``1`` disables parallelism.
        **solve_ivp_kwargs
            Additional keyword arguments forwarded to ``solve_ivp``
            (e.g. ``rtol``, ``atol``, ``max_step``).

        Returns
        -------
        np.ndarray
            Trajectory array, shape ``(n_particles, n_times, d)``.
        """
        ics = np.asarray(initial_conditions, dtype=np.float64)
        t_vec = np.asarray(time_vector, dtype=np.float64)

        n_particles = ics.shape[0]
        d = ics.shape[1]
        n_times = len(t_vec)
        t_span = (t_vec[0], t_vec[-1])
        wrap = self._periodic_wrapper() if wrap_periodic else None
        if wrap is not None:
            ics = wrap(ics)

        states = np.full((n_particles, n_times, d), np.nan)

        def _integrate_one(i: int, ic: np.ndarray) -> tuple[int, np.ndarray]:
            def rhs(_t: float, _y: np.ndarray) -> np.ndarray:
                state = wrap(_y) if wrap is not None else _y
                return self.velocity(state, _t)

            sol = solve_ivp(
                rhs,
                t_span,
                ic,
                method=method,
                t_eval=t_vec,
                dense_output=True,
                **solve_ivp_kwargs,
            )
            row = np.full((n_times, d), np.nan)
            n_avail = sol.y.shape[1]
            row[:n_avail] = sol.y.T
            if not sol.success and n_avail < n_times and sol.sol is not None:
                t_remain = t_vec[n_avail:]
                t_clamp = np.clip(t_remain, sol.t[0], sol.t[-1])
                row[n_avail:] = sol.sol(t_clamp).T
            if wrap is not None:
                row = wrap(row)
            return i, row

        max_workers = os.cpu_count() if n_jobs == -1 else n_jobs

        if max_workers == 1:
            for i, ic in enumerate(ics):
                _, row = _integrate_one(i, ic)
                states[i] = row
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(_integrate_one, i, ic): i
                    for i, ic in enumerate(ics)
                }
                for future in as_completed(futures):
                    i, row = future.result()
                    states[i] = row

        return states

    def _periodic_wrapper(self):
        domain = self.domain or {}
        ranges = domain.get("domain")
        periodic = domain.get("periodic")
        if ranges is None or periodic is None or not any(periodic):
            return None

        bounds = np.asarray(ranges, dtype=float)
        periodic_mask = np.asarray(periodic, dtype=bool)
        lows = bounds[:, 0]
        widths = bounds[:, 1] - bounds[:, 0]
        valid = periodic_mask & np.isfinite(widths) & (widths > 0)
        if not np.any(valid):
            return None

        def wrap(values: np.ndarray) -> np.ndarray:
            arr = np.asarray(values, dtype=float).copy()
            arr[..., valid] = (
                (arr[..., valid] - lows[valid]) % widths[valid]
            ) + lows[valid]
            return arr

        return wrap

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"{type(self).__name__}(parameters={self._parameters!r})"
