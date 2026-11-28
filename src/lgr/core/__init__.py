"""Core subpackage — data structures, DataFrame construction, and pipeline orchestration."""

from lgr.core.particle import Particle
from lgr.core.dataframe import generate_dataframe
from lgr.core.pipeline import compute_jacobians, compute_metrics, generate_fields

__all__ = [
    "Particle",
    "generate_dataframe",
    "compute_jacobians",
    "compute_metrics",
    "generate_fields",
]
