"""
Cauchy–Green deformation tensor computation.

Not a user-facing metric itself, but a prerequisite for FTLE and other
deformation-based diagnostics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lgr.core.dataframe import COL_C, COL_RELF


class CauchyGreenTensor:
    """Compute the right Cauchy–Green tensor *C = Fₜᵀ Fₜ* from composed Jacobians.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with ``relF`` column.
    idx0 : int
        Start time-step index.
    idx1 : int
        End time-step index (exclusive for composition).
    n_particles : int
        Total number of particles.
    d : int
        Spatial dimension.

    Returns
    -------
    np.ndarray
        Cauchy–Green tensor array, shape ``(d, d, n_particles)``.
    """

    @staticmethod
    def compute(
        df: pd.DataFrame,
        idx0: int,
        idx1: int,
        n_particles: int,
        d: int,
    ) -> np.ndarray:
        """Vectorized Cauchy–Green tensor computation.

        Composes one-step Jacobians over [idx0, idx1) for all particles
        simultaneously using batched matrix multiplication, then computes
        C = Aᵀ A via ``np.einsum``.
        """
        C_list = np.full((d, d, n_particles), np.nan)

        relF_0 = df.iloc[idx0][COL_RELF]
        relF_end = df.iloc[idx1 - 1][COL_RELF]
        if relF_0 is None or relF_end is None:
            return C_list

        valid = ~np.isnan(relF_0[0, 0, :]) & ~np.isnan(relF_end[0, 0, :])
        valid_idx = np.where(valid)[0]
        if len(valid_idx) == 0:
            return C_list

        n_valid = len(valid_idx)

        # A_batch: (n_valid, d, d) — accumulated flow-map Jacobian
        A_batch = np.broadcast_to(np.eye(d), (n_valid, d, d)).copy()

        for t in range(idx0, idx1):
            F_t = df.iloc[t][COL_RELF]  # (d, d, n_particles)
            if F_t is None:
                A_batch[:] = np.nan
                break

            # Extract valid particles: (d, d, n_valid) → (n_valid, d, d)
            F_valid = np.ascontiguousarray(F_t[:, :, valid_idx].transpose(2, 0, 1))

            # Mark particles that have NaN at this step
            nan_mask = np.any(np.isnan(F_valid.reshape(n_valid, -1)), axis=1)
            A_batch[nan_mask] = np.nan

            # Batched matrix multiply: A = F_t @ A  for each particle
            A_batch = np.einsum("nij,njk->nik", F_valid, A_batch)

        # C = Aᵀ A  batched: C_ij = Σ_k A_ki A_kj
        C_batch = np.einsum("nki,nkj->nij", A_batch, A_batch)

        # Write back: (n_valid, d, d) → (d, d, n_valid)
        C_list[:, :, valid_idx] = C_batch.transpose(1, 2, 0)

        return C_list
