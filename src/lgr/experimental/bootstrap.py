"""Experimental bootstrap deformation estimator scaffold."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    """Bootstrap summary statistics."""

    mean: np.ndarray
    variance: np.ndarray
    confidence_interval: np.ndarray
    quantiles: Mapping[float, np.ndarray]
    sample_count: np.ndarray
    valid: np.ndarray
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BootstrapDeformationResult:
    """Bootstrap summary for one local deformation-gradient fit."""

    F: np.ndarray
    valid: bool
    mean: np.ndarray
    variance: np.ndarray
    confidence_interval: np.ndarray
    sample_count: int
    valid_sample_count: int
    validation_residual: float | None
    sample_residuals: np.ndarray
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class BootstrapDeformationEstimator:
    """Bootstrap wrapper around a local deformation estimator.

    The wrapped estimator may return either a raw ``(dim, dim)`` deformation
    gradient or a structured object with ``F`` and ``valid`` fields.
    """

    estimator: Callable[..., Any]
    n_samples: int
    sample_size: int | float
    random_state: int | None = None
    confidence: float = 0.95
    condition_threshold: float = 1.0e12
    min_valid_samples: int = 1
    aggregation: str = "mean"
    trim_keep: float = 0.25
    oob_score: str = "rms"
    """Aggregation policy for the bootstrap samples.

    ``"mean"`` reproduces the historical behaviour: a plain NaN-mean over all
    valid samples, ignoring the out-of-bag residuals entirely.

    ``"trimmed_median"`` is the plan's (section 8) recommendation: rank valid
    samples by their out-of-bag residual, keep the best ``trim_keep``
    fraction, and report the elementwise median of the survivors. Training
    residual is never consulted. This is what makes the estimator robust to a
    few corrupted tracers: fits whose bag contained them predict their
    out-of-bag neighbours badly and are trimmed away.
    """

    def summarize(self, samples: np.ndarray, *, confidence: float = 0.95) -> BootstrapResult:
        """Summarize an existing bootstrap sample stack.

        ``samples`` must have sample axis first. NaN values are ignored.
        """

        if self.n_samples < 1:
            raise ValueError("n_samples must be at least 1")
        sample_array = np.asarray(samples, dtype=float)
        if sample_array.ndim < 1:
            raise ValueError("samples must have at least one dimension")

        alpha = (1.0 - confidence) / 2.0
        mean = np.nanmean(sample_array, axis=0)
        variance = np.nanvar(sample_array, axis=0, ddof=1)
        low = np.nanquantile(sample_array, alpha, axis=0)
        high = np.nanquantile(sample_array, 1.0 - alpha, axis=0)
        quantiles = {
            alpha: low,
            0.5: np.nanquantile(sample_array, 0.5, axis=0),
            1.0 - alpha: high,
        }
        sample_count = np.sum(np.isfinite(sample_array), axis=0)
        valid = sample_count > 0
        return BootstrapResult(
            mean=mean,
            variance=variance,
            confidence_interval=np.stack([low, high], axis=0),
            quantiles=quantiles,
            sample_count=sample_count,
            valid=valid,
            metadata={
                "confidence": confidence,
                "random_state": self.random_state,
                "n_samples": self.n_samples,
                "sample_size": self.sample_size,
            },
        )

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> BootstrapDeformationResult:
        """Fit bootstrap neighbor subsets and summarize ``F``."""

        if self.n_samples < 1:
            raise ValueError("n_samples must be at least 1")
        if self.min_valid_samples < 1:
            raise ValueError("min_valid_samples must be at least 1")
        if self.aggregation not in ("mean", "trimmed_median"):
            raise ValueError(f"unknown aggregation: {self.aggregation!r}")
        if self.oob_score not in ("rms", "median"):
            raise ValueError(f"unknown oob_score: {self.oob_score!r}")
        if not 0.0 < self.trim_keep <= 1.0:
            raise ValueError("trim_keep must be in (0, 1]")

        x0 = np.asarray(X0, dtype=float)
        x1 = np.asarray(X1, dtype=float)
        if x0.ndim != 2 or x1.ndim != 2 or x0.shape != x1.shape:
            raise ValueError("X0 and X1 must have matching shape (dim, n_neighbors)")
        dim, n_neighbors = x0.shape
        if not (np.all(np.isfinite(x0)) and np.all(np.isfinite(x1))):
            return self._invalid(dim, "non_finite_inputs")

        subset_size = _bootstrap_sample_size(self.sample_size, n_neighbors)
        if subset_size < dim:
            return self._invalid(dim, "insufficient_sample_size")
        if n_neighbors < subset_size:
            return self._invalid(dim, "insufficient_neighbors")

        rng = np.random.default_rng(self.random_state)
        estimates = np.full((self.n_samples, dim, dim), np.nan, dtype=float)
        residuals = np.full(self.n_samples, np.nan, dtype=float)
        valid_samples = 0

        for sample_idx in range(self.n_samples):
            sample = rng.choice(n_neighbors, size=subset_size, replace=True)
            unique_sample = np.unique(sample)
            if unique_sample.size < dim:
                continue
            local = self.estimator(x0[:, sample], x1[:, sample])
            F = _extract_F(local)
            if F is None or F.shape != (dim, dim) or not np.all(np.isfinite(F)):
                continue
            condition = getattr(local, "condition_number", 0.0)
            if condition is not None and (
                not np.isfinite(condition) or float(condition) > self.condition_threshold
            ):
                continue

            estimates[sample_idx] = F
            valid_samples += 1

            out_of_bag = np.setdiff1d(np.arange(n_neighbors), unique_sample)
            if out_of_bag.size:
                residual = x1[:, out_of_bag] - F @ x0[:, out_of_bag]
                norms = np.sqrt(np.sum(residual * residual, axis=0))
                if self.oob_score == "median":
                    # Robust to corrupted out-of-bag neighbours: a gross
                    # outlier inflates every fit's RMS score identically and
                    # destroys the ranking; the median ignores it.
                    residuals[sample_idx] = float(np.median(norms))
                else:
                    residuals[sample_idx] = float(np.sqrt(np.mean(norms**2)))

        if self.aggregation == "trimmed_median":
            finite_res = np.where(np.isfinite(residuals), residuals, np.inf)
            has_f = np.all(np.isfinite(estimates.reshape(self.n_samples, -1)), axis=1)
            finite_res = np.where(has_f, finite_res, np.inf)
            n_rankable = int(np.sum(np.isfinite(finite_res)))
            if n_rankable > 0:
                n_keep = max(1, int(math.ceil(self.trim_keep * n_rankable)))
                keep_idx = np.argsort(finite_res)[:n_keep]
                trimmed = np.full_like(estimates, np.nan)
                trimmed[keep_idx] = estimates[keep_idx]
                summary = self.summarize(trimmed, confidence=self.confidence)
                F = np.nanmedian(trimmed, axis=0)
            else:
                summary = self.summarize(estimates, confidence=self.confidence)
                F = summary.mean
        else:
            summary = self.summarize(estimates, confidence=self.confidence)
            F = summary.mean
        valid = (
            valid_samples >= self.min_valid_samples
            and F.shape == (dim, dim)
            and np.all(np.isfinite(F))
        )
        validation_residual = (
            float(np.nanmean(residuals))
            if np.any(np.isfinite(residuals))
            else None
        )
        return BootstrapDeformationResult(
            F=F,
            valid=bool(valid),
            mean=summary.mean,
            variance=summary.variance,
            confidence_interval=summary.confidence_interval,
            sample_count=int(self.n_samples),
            valid_sample_count=int(valid_samples),
            validation_residual=validation_residual,
            sample_residuals=residuals,
            metadata={
                **dict(summary.metadata),
                "condition_threshold": self.condition_threshold,
                "min_valid_samples": self.min_valid_samples,
                "subset_size": subset_size,
                "aggregation": self.aggregation,
                "trim_keep": self.trim_keep,
                "invalid_reason": None if valid else "insufficient_valid_samples",
            },
        )

    def _invalid(self, dim: int, reason: str) -> BootstrapDeformationResult:
        F = np.full((dim, dim), np.nan, dtype=float)
        variance = np.full_like(F, np.nan)
        confidence_interval = np.full((2, dim, dim), np.nan, dtype=float)
        return BootstrapDeformationResult(
            F=F,
            valid=False,
            mean=F,
            variance=variance,
            confidence_interval=confidence_interval,
            sample_count=int(max(self.n_samples, 0)),
            valid_sample_count=0,
            validation_residual=None,
            sample_residuals=np.full(max(self.n_samples, 0), np.nan, dtype=float),
            metadata={
                "reason": reason,
                "confidence": self.confidence,
                "random_state": self.random_state,
                "n_samples": self.n_samples,
                "sample_size": self.sample_size,
            },
        )


def _bootstrap_sample_size(sample_size: int | float, n_neighbors: int) -> int:
    if isinstance(sample_size, float) and 0.0 < sample_size <= 1.0:
        return max(1, int(math.ceil(sample_size * n_neighbors)))
    size = int(sample_size)
    if size < 1:
        raise ValueError("sample_size must be positive")
    return min(size, n_neighbors)


def _extract_F(result: Any) -> np.ndarray | None:
    if isinstance(result, np.ndarray):
        return np.asarray(result, dtype=float)
    if not bool(getattr(result, "valid", True)):
        return None
    F = getattr(result, "F", None)
    return None if F is None else np.asarray(F, dtype=float)
