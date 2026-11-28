"""
Preprocessing — data cleaning utilities for Lagrangian trajectory data.

These functions operate either on raw :class:`~lgr.core.particle.Particle`
lists (before ``generate_dataframe``) or on the pipeline DataFrame (after
``compute_jacobians``).  They are designed to be composed in any order.

Pre-regression (operate on ``list[Particle]``):

* :func:`remove_outlier_particles` — remove entire trajectories that are
  statistical outliers (total displacement, mean speed, etc.).
* :func:`smooth_trajectories` — temporal smoothing of positions (Savitzky-Golay
  or moving average) to reduce GPS / integration noise.
* :func:`remove_stalled_particles` — drop particles whose total displacement
  is negligible (stuck on land masks, NaN-fill regions).
* :func:`clip_to_domain` — invalidate positions that leave a bounding box.

Post-regression (operate on the DataFrame):

* :func:`filter_jacobians_by_det` — discard F with ``det(F) < 0`` or
  ``|det(F) - 1|`` exceeding a compressibility tolerance.
* :func:`smooth_velocity_gradients` — temporal exponential-moving-average
  or boxcar smoothing of the L tensor.
* :func:`filter_displacement_coherence` — reject particles whose one-step
  displacement deviates strongly from their neighbours.
"""

from lgr.preprocessing.trajectories import (
    remove_outlier_particles,
    smooth_trajectories,
    remove_stalled_particles,
    clip_to_domain,
)
from lgr.preprocessing.jacobians import (
    filter_jacobians_by_det,
    smooth_velocity_gradients,
    filter_displacement_coherence,
)

__all__ = [
    "remove_outlier_particles",
    "smooth_trajectories",
    "remove_stalled_particles",
    "clip_to_domain",
    "filter_jacobians_by_det",
    "smooth_velocity_gradients",
    "filter_displacement_coherence",
]
