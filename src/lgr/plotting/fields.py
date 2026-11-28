"""
Scalar field visualisation — plot LCS diagnostic fields on a 2-D grid.
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

from lgr.plotting.colormaps import register_colormaps


def plot_metrics(
    df,
    xvec: np.ndarray,
    yvec: np.ndarray,
    tstep: int = 0,
    metrics: Sequence[str] | None = None,
    show_particles: bool = True,
    figsize: tuple[float, float] = (12, 6),
    *,
    ax: np.ndarray | None = None,
) -> plt.Figure:
    """Plot interpolated LCS scalar fields at a given time step.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a ``ScalarFields`` column (after
        :func:`~lgr.core.pipeline.generate_fields`).
    xvec, yvec : np.ndarray
        Grid vectors used during interpolation.
    tstep : int
        Time-step index to plot.
    metrics : sequence of str, optional
        Metric keys to plot (subset of ``ScalarFields`` keys).
        Defaults to ``["ftle", "lavd", "dra", "vort"]``.
    show_particles : bool
        Overlay particle positions as grey dots.
    figsize : tuple
        Figure size.
    ax : ndarray of Axes, optional
        Pre-allocated axes to draw on (must match the number of metrics).

    Returns
    -------
    matplotlib.figure.Figure
    """
    register_colormaps()

    if metrics is None:
        metrics = ["ftle", "lavd", "dra", "vort"]

    X, Y = np.meshgrid(xvec, yvec)
    xlim = [float(np.min(xvec)), float(np.max(xvec))]
    ylim = [float(np.min(yvec)), float(np.max(yvec))]

    dft = df.iloc[tstep]
    scalar_fields = dft.get("ScalarFields", {}) or {}

    # Layout: up to 2×2 if 4 metrics, else single row
    n = len(metrics)
    if ax is None:
        nrows = 2 if n > 2 else 1
        ncols = (n + 1) // 2 if n > 2 else n
        fig, axes = plt.subplots(
            nrows, ncols, sharex=True, sharey=True, figsize=figsize,
            squeeze=False,
        )
        plt.subplots_adjust(hspace=0.08, wspace=0.15)
    else:
        axes = np.atleast_2d(ax)
        fig = axes.flat[0].figure

    _cmap_map = {
        "ftle": "gray2hot",
        "lavd": "gray2cool",
        "dra": "highContrast_b2r_white",
        "vort": "bwr",
    }

    pos = dft.get("positions")
    for idx, key in enumerate(metrics):
        r, c = divmod(idx, axes.shape[1])
        a = axes[r, c]

        field = scalar_fields.get(key)
        if field is None:
            a.set_title(key.upper())
            continue

        field = np.squeeze(field)
        cmap_name = _cmap_map.get(key, "viridis")

        if key in ("dra", "vort"):
            vmax = float(np.nanmax(np.abs(field)))
            clim = (-vmax, vmax)
        elif key == "ftle":
            fmax = float(np.nanmax(field))
            clim = (0, fmax - 0.25 * fmax)
        else:
            clim = (0, float(np.nanmax(field)))

        im = a.pcolormesh(X, Y, field, cmap=cmap_name,
                          vmin=clim[0], vmax=clim[1])
        if show_particles and pos is not None:
            a.scatter(pos[:, 0], pos[:, 1], s=2,
                      c=[[0.6, 0.6, 0.6, 0.7]])
        a.axis("scaled")
        a.set_xlim(xlim)
        a.set_ylim(ylim)

        divider = make_axes_locatable(a)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        fig.colorbar(im, cax=cax)
        a.set_title(key.upper())

    # Hide leftover axes
    for idx in range(len(metrics), axes.size):
        axes.flat[idx].set_visible(False)

    return fig
