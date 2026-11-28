"""
Custom colormaps for LCS visualisation.

Call :func:`register_colormaps` once to register all custom colormaps with
Matplotlib so they can be used by name (e.g. ``cmap="gray2hot"``).
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Colormap definitions
# ---------------------------------------------------------------------------

_COLORMAP_DEFS: dict[str, list[tuple[float, str]]] = {
    "highContrast_b2r_black": [
        (0.0, "darkblue"), (0.1, "blue"), (0.4, "cyan"),
        (0.5, "black"), (0.6, "yellow"),
        (0.9, "red"), (1.0, "darkred"),
    ],
    "b2r_black": [
        (0.0, "blue"), (0.5, "black"), (1.0, "red"),
    ],
    "highContrast_b2r_white": [
        (0.0, "cyan"), (0.2, "blue"), (0.3, "darkblue"),
        (0.5, "white"), (0.7, "darkred"),
        (0.8, "red"), (1.0, "yellow"),
    ],
    "gray2cool": [
        (0.0, "white"), (0.5, "black"),
        (0.65, "darkblue"), (0.85, "blue"), (1.0, "cyan"),
    ],
    "gray2blue": [
        (0.0, "white"), (0.25, "gray"), (0.7, "blue"),
        (0.9, "darkblue"), (1.0, "midnightblue"),
    ],
    "gray2hot": [
        (0.0, "white"), (0.5, "black"),
        (0.65, "darkred"), (0.85, "red"), (1.0, "yellow"),
    ],
    "gray2red": [
        (0.0, "white"), (0.25, "gray"), (0.7, "red"),
        (0.9, "firebrick"), (1.0, "maroon"),
    ],
    "cool2gray2hot": [
        (0.0, "cyan"), (0.05, "blue"), (0.1, "darkblue"),
        (0.2, "black"), (0.5, "white"), (0.8, "black"),
        (0.9, "darkred"), (0.95, "red"), (1.0, "yellow"),
    ],
}

_registered = False


def register_colormaps() -> None:
    """Register all custom colormaps with Matplotlib (idempotent).

    Also registers the reversed variant of each colormap (suffixed
    with ``_r``).
    """
    global _registered
    if _registered:
        return

    for name, stops in _COLORMAP_DEFS.items():
        cmap = LinearSegmentedColormap.from_list(name, stops)
        try:
            mpl.colormaps.register(cmap)
            mpl.colormaps.register(cmap=cmap.reversed())
        except ValueError:
            pass  # Already registered from a previous session

    _registered = True


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def invert_cmap(cmap_name: str, *, register: bool = True) -> LinearSegmentedColormap:
    """Return an RGB-inverted copy of an existing colormap.

    Parameters
    ----------
    cmap_name : str
        Name of the source colormap.
    register : bool
        If ``True``, the inverted colormap is registered under the same
        name (overwriting the original).

    Returns
    -------
    LinearSegmentedColormap
    """
    cmap = mpl.colormaps[cmap_name]
    rgb = cmap(np.linspace(0, 1, 10))[:, :3]
    rgb_inv = 1 - rgb
    out = LinearSegmentedColormap.from_list(cmap_name, rgb_inv, N=256)
    if register:
        try:
            mpl.colormaps.register(out)
        except ValueError:
            pass
    return out


def stitch_colormaps(
    data: np.ndarray,
    cm1: str,
    cm2: str,
    stitch_at: float | str = "mid",
    name: str = "stitched_cmap",
) -> LinearSegmentedColormap:
    """Stitch two colormaps at a data-dependent midpoint.

    Parameters
    ----------
    data : np.ndarray
        Data array used to determine the stitch point.
    cm1, cm2 : str
        Names of the two colormaps to stitch.
    stitch_at : float or ``"mid"``
        Data value at which to stitch.  ``"mid"`` uses the data midpoint.
    name : str
        Name for the resulting colormap.

    Returns
    -------
    LinearSegmentedColormap
    """
    dmin = float(np.nanmin(data))
    dmax = float(np.nanmax(data))
    if stitch_at == "mid":
        prop = 0.5
    else:
        stitch_val = float(stitch_at)
        if stitch_val > dmax or stitch_val < dmin:
            prop = 0.5
        else:
            prop = abs(stitch_val - dmin) / abs(dmax - dmin)

    vec1 = np.linspace(0, 1, int(round(512 * prop)))
    vec2 = np.linspace(0, 1, int(round(512 * (1 - prop))))

    colors1 = plt.colormaps[cm1](vec1)
    colors2 = plt.colormaps[cm2](vec2)

    cmap_vec = np.vstack((colors1, colors2))
    return LinearSegmentedColormap.from_list(name, cmap_vec)
