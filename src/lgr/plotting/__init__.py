"""Plotting subpackage — visualization utilities for LCS fields and trajectories."""

from lgr.plotting.colormaps import register_colormaps
from lgr.plotting.fields import plot_metrics
from lgr.plotting.trajectories import plot_trajectories

__all__ = [
    "register_colormaps",
    "plot_metrics",
    "plot_trajectories",
]
