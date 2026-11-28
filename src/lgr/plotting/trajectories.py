"""
Trajectory visualisation.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_trajectories(
    trajectories: np.ndarray,
    cmap_name: str = "rainbow",
    *,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (8, 4),
) -> plt.Figure:
    """Plot 2-D particle trajectories coloured by particle index.

    Parameters
    ----------
    trajectories : np.ndarray
        Array of shape ``(n_particles, n_times, d)`` where ``d >= 2``.
    cmap_name : str
        Matplotlib colormap name (default ``"rainbow"``).
    ax : matplotlib.axes.Axes, optional
        Pre-existing axes.  If ``None`` a new figure is created.
    figsize : tuple
        Figure size if creating a new figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n_particles, n_times, dim = trajectories.shape

    cmap = plt.colormaps[cmap_name]
    colors = cmap(np.linspace(0, 1, n_particles))

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.figure

    ax.set_aspect("equal")

    for i in range(n_particles):
        ax.plot(
            trajectories[i, :, 0],
            trajectories[i, :, 1],
            color=colors[i],
            linewidth=0.5,
        )

    return fig
