"""Compatibility shim: the batched estimators moved into the library.

They were library code living under ``experiments``, reachable only from
figure modules. They now live in :mod:`lgr.regression.batched` (estimators)
and :mod:`lgr.flows.integration` (integration and composition), and back the
public ``fit_*`` functions.

This module re-exports them so existing imports keep working.
"""

from __future__ import annotations

from lgr.flows.integration import (
    ComposedResult,
    IntegrationResult,
    add_position_noise,
    compose_deformation,
    flow_gradient,
    flow_velocity,
    ftle_from_F,
    integrate_particles,
    relative_F_error,
)
from lgr.regression.batched import (
    GP_KERNEL_FAMILIES,
    OPTIMIZED_GP_CANDIDATES,
    batched_anchored_gp_deformation,
    batched_bootstrap_polynomial,
    batched_optimized_gp_deformation,
    batched_polynomial_deformation,
    polynomial_terms,
)

__all__ = [
    "ComposedResult",
    "IntegrationResult",
    "GP_KERNEL_FAMILIES",
    "OPTIMIZED_GP_CANDIDATES",
    "add_position_noise",
    "batched_anchored_gp_deformation",
    "batched_bootstrap_polynomial",
    "batched_optimized_gp_deformation",
    "batched_polynomial_deformation",
    "compose_deformation",
    "flow_gradient",
    "flow_velocity",
    "ftle_from_F",
    "integrate_particles",
    "polynomial_terms",
    "relative_F_error",
]
