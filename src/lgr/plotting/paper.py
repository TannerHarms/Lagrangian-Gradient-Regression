"""Shared figure style for Paper 1 figures.

Every paper figure should import from here so the whole figure set reads as one
visual system: one palette, one set of mark specs, one save path that emits both
a vector PDF (for the manuscript) and a raster PNG (for review threads).

Palette rationale
-----------------
The estimator axis is *mixed*: polynomial order is an ordered variable, while
the GP variants are unordered identities. They are therefore encoded
differently.

* ``BASELINE`` -- first-order LGR. Neutral grey, dashed. It is the reference
  every other series is measured against, not a peer, so it is deliberately
  achromatic and recedes.
* ``POLYNOMIAL`` -- a two-step blue ramp, light to dark with increasing order.
  Order is magnitude, so it gets a sequential encoding.
* ``GP`` / ``GP_ALT`` -- distinct categorical hues for the anchored and
  optimized Gaussian-process estimators.

The categorical slots were checked with the dataviz palette validator against a
light surface: lightness band PASS, chroma floor PASS, CVD separation PASS
(worst adjacent pair dE 22.1, deutan), normal-vision floor PASS (dE 21.9). The
validator raises a contrast warning for the two lightest slots; that is
discharged by direct end-labels on every series, so identity never rests on
colour alone. Marker shape is a third, redundant identity channel.

These figures are print artifacts on a white page, so no dark-mode variant is
provided.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

BASELINE = "#6b7280"      # 1st-order LGR — neutral reference
POLYNOMIAL_LIGHT = "#4f9dcb"
POLYNOMIAL_DARK = "#18578f"
GP = "#e8722c"
GP_ALT = "#7a5195"

INK = "#1f2328"
INK_MUTED = "#5b6472"
GRID = "#dfe3e8"
SURFACE = "#ffffff"
GUIDE = "#b0b6bd"

#: Diverging pair for "better / worse" fields, with a neutral grey midpoint.
DIVERGING = (POLYNOMIAL_DARK, "#e8e8e6", "#b03030")


def estimator_style(key: str) -> dict[str, Any]:
    """Return colour, marker, dash and z-order for one estimator series.

    Marker and dash are redundant with colour on purpose: the figures must
    survive greyscale printing and colour-vision deficiency.
    """

    table: dict[str, dict[str, Any]] = {
        "order_1": dict(color=BASELINE, marker="o", linestyle=(0, (4, 2)), zorder=2),
        "order_2": dict(color=POLYNOMIAL_LIGHT, marker="s", linestyle="-", zorder=3),
        "order_3": dict(color="#2470a8", marker="^", linestyle="-", zorder=4),
        "order_4": dict(color=POLYNOMIAL_DARK, marker="v", linestyle="-", zorder=4),
        "order_5": dict(color="#0a2440", marker="P", linestyle="-", zorder=4),
        "anchored_gp": dict(color=GP, marker="D", linestyle="-", zorder=5),
        "anchored_gp_mean": dict(color=GP, marker="d", linestyle=(0, (2, 2)), zorder=5),
        "optimized_gp": dict(color=GP_ALT, marker="*", linestyle="-", zorder=5),
        # The GP's prior mean, one series per choice (figure S13). Linear
        # keeps the production-GP emphasis; the other means are sensitivity
        # variants in the same hue family.
        "gp_prior_zero": dict(color="#f0a877", marker="d", linestyle=(0, (2, 2)), zorder=4),
        "gp_prior_identity": dict(color=GP, marker="D", linestyle="-", zorder=5),
        "gp_prior_linear": dict(color=GP_ALT, marker="^", linestyle=(0, (5, 1.5)), zorder=6),
        "gp_prior_quadratic": dict(color="#5c1f03", marker="s", linestyle="-", zorder=6),
    }
    if key not in table:
        raise KeyError(f"no paper style registered for estimator {key!r}")
    return dict(table[key])


ESTIMATOR_LABELS: Mapping[str, str] = {
    "order_1": "1st order (LGR)",
    "order_2": "2nd order",
    "order_3": "3rd order",
    "order_4": "4th order",
    "order_5": "5th order",
    "anchored_gp": "anchored GP",
    "anchored_gp_mean": "anchored GP (mean only)",
    "optimized_gp": "optimized GP",
    "gp_prior_zero": "zero prior mean",
    "gp_prior_identity": "identity prior mean",
    "gp_prior_linear": "linear prior mean",
    "gp_prior_quadratic": "quadratic prior mean",
}

#: The paper's headline model suite (outline section 6): standard first-order
#: LGR, the interpretable quadratic model, the high-order polynomial benchmark,
#: and the fixed-hyperparameter anchored GP. Figures comparing methods should
#: default to this suite; order sweeps (p = 1..5) are the synthetic-recovery
#: exception.
MODEL_SUITE: tuple[str, ...] = ("order_1", "order_2", "order_4", "anchored_gp")


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

_RC: dict[str, Any] = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.titleweight": "medium",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK_MUTED,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "lines.linewidth": 2.0,
    "lines.markersize": 5.0,
    "lines.markeredgewidth": 0.0,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "axes.grid": False,
    "legend.frameon": False,
    "figure.dpi": 130,
    "savefig.dpi": 400,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def use_paper_style() -> None:
    """Apply the paper rcParams globally."""

    mpl.rcParams.update(_RC)


def style_axis(ax, *, xlabel: str | None = None, ylabel: str | None = None,
               title: str | None = None, grid_axis: str = "both") -> None:
    """Apply recessive grid and labels to one axis.

    The grid is drawn *behind* the marks -- never through a filled shape.
    """

    if grid_axis != "none":
        ax.grid(True, axis=grid_axis, which="major", color=GRID, linewidth=0.7, alpha=1.0)
        ax.set_axisbelow(True)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title, color=INK)


def add_slope_guide(
    ax,
    slope: float,
    *,
    anchor: tuple[float, float],
    decade_span: float = 0.55,
    label: str | None = None,
    color: str = GUIDE,
) -> None:
    """Draw a reference power-law guide on a log-log axis.

    ``anchor`` is the (x, y) data coordinate of the guide's left end. The guide
    spans ``decade_span`` decades in x. This is what makes an ``O(h^p)`` claim
    checkable by eye instead of asserted in the caption.
    """

    x0, y0 = anchor
    x1 = x0 * 10.0**decade_span
    y1 = y0 * (x1 / x0) ** slope
    ax.plot([x0, x1], [y0, y1], color=color, linewidth=1.1, linestyle="-",
            zorder=1, solid_capstyle="butt")
    if label is None:
        label = f"$h^{{{slope:g}}}$"
    ax.annotate(
        label,
        xy=(np.sqrt(x0 * x1), np.sqrt(y0 * y1)),
        xytext=(3, -9),
        textcoords="offset points",
        color=color,
        fontsize=8,
        ha="left",
        va="top",
    )


def label_line_end(ax, x: Sequence[float], y: Sequence[float], text: str,
                   color: str, *, dx: float = 1.06, fontsize: float = 8.5,
                   va: str = "center") -> None:
    """Place a direct label at the right end of a series.

    Direct labels are the primary identity channel in these figures; the legend
    is a secondary aid. This is also what discharges the validator's contrast
    warning on the lighter slots.
    """

    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not np.any(finite):
        return
    idx = np.where(finite)[0][-1]
    ax.annotate(
        text,
        xy=(x_arr[idx], y_arr[idx]),
        xytext=(x_arr[idx] * dx, y_arr[idx]),
        color=color,
        fontsize=fontsize,
        ha="left",
        va=va,
        annotation_clip=False,
    )


def panel_tag(ax, tag: str) -> None:
    """Add an ``(a)``-style panel tag outside the axes."""

    ax.annotate(
        tag,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(-30, 14),
        textcoords="offset points",
        fontsize=10,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
    )


def plot_error_ecdf(
    ax,
    values: Sequence[float] | np.ndarray,
    *,
    color: str,
    label: str | None = None,
    n_attempted: int | None = None,
    linestyle: str = "-",
    linewidth: float = 2.0,
    zorder: int = 3,
) -> float:
    """Draw an empirical CDF of an error distribution and return the valid fraction.

    This is the house encoding for every error comparison in the paper, and it
    exists because point summaries cannot describe these distributions. Local
    deformation errors are heavy-tailed: a mean is dominated by a handful of
    degenerate neighbourhoods, while a median hides exactly those failures.
    An ECDF shows both at once --

    * the median is where the curve crosses 0.5;
    * the tail is the top of the curve, drawn rather than collapsed;
    * crossovers between methods are visible, and are themselves a result.

    Passing ``n_attempted`` normalizes against everything that was *tried*
    rather than everything that succeeded, so an estimator that is valid on
    82% of neighbourhoods rises only to 0.82. Validity then becomes geometry
    in the same panel instead of a separate table.
    """

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    total = int(n_attempted) if n_attempted is not None else finite.size
    if total <= 0 or finite.size == 0:
        return 0.0

    ordered = np.sort(finite)
    fraction = np.arange(1, ordered.size + 1, dtype=float) / float(total)

    # Step plot: the ECDF is piecewise constant, so a stepped line is the
    # honest rendering. `post` places the riser at each observation.
    ax.step(ordered, fraction, where="post", color=color, linewidth=linewidth,
            linestyle=linestyle, label=label, zorder=zorder, solid_capstyle="butt")
    valid_fraction = float(fraction[-1])
    if valid_fraction < 0.999:
        # Mark the truncation so a short curve reads as "failed here", not
        # "ran out of data".
        ax.plot([ordered[-1]], [valid_fraction], marker="o", markersize=4.0,
                color=color, markeredgecolor="white", markeredgewidth=0.7,
                zorder=zorder + 1)
    return valid_fraction


def save_figure(fig, path: str | Path, *, formats: Iterable[str] = ("pdf", "png")) -> list[Path]:
    """Save a figure as vector PDF (manuscript) and raster PNG (review)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for suffix in formats:
        out = target.with_suffix(f".{suffix}")
        fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
        written.append(out)
    return written


__all__ = [
    "BASELINE",
    "POLYNOMIAL_LIGHT",
    "POLYNOMIAL_DARK",
    "GP",
    "GP_ALT",
    "DIVERGING",
    "ESTIMATOR_LABELS",
    "estimator_style",
    "use_paper_style",
    "style_axis",
    "add_slope_guide",
    "label_line_end",
    "MODEL_SUITE",
    "panel_tag",
    "plot_error_ecdf",
    "save_figure",
]
