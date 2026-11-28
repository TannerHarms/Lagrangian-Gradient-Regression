"""
LGR — Lagrangian Gradient Regression
=====================================

A modular Python package for estimating flow-map Jacobians from sparse
Lagrangian trajectory data and computing Lagrangian coherent structure (LCS)
diagnostics.

Reference
---------
Harms, T. D., Brunton, S. L., & McKeon, B. J. (2024).
*Lagrangian gradient regression for the detection of coherent structures
from sparse trajectory data*. R. Soc. Open Sci. **11**, 240586.
https://doi.org/10.1098/rsos.240586
"""

from __future__ import annotations

__version__ = "0.1.0"

# Core
from lgr.core.particle import Particle
from lgr.core.dataframe import generate_dataframe
from lgr.core.pipeline import compute_jacobians, compute_metrics, generate_fields
from lgr.array_api import (
    DeformationResult,
    ErrorResult,
    MetricResult,
    NeighborResult,
    TrajectoryData,
    as_trajectory_data,
    build_knn_neighbors,
    compute_lcs_metrics,
    estimate_error,
    fit_deformation,
    fit_deformation_from_dataframe,
    neighbors_from_dataframe,
    trajectory_data_from_dataframe,
)

# Regression kernels
from lgr.regression.base import RegressionKernel
from lgr.regression.pseudoinverse import PseudoinverseRegression
from lgr.regression.gaussian import GaussianKernelRegression
from lgr.regression.epanechnikov import EpanechnikovRegression
from lgr.regression.lowess import LOWESSRegression
from lgr.regression.gpr import GPRegression
from lgr.regression import (
    WEIGHT_KERNELS,
    WeightSpec,
    AnchoredGPDeformationRegression,
    BootstrapDeformationEstimator,
    BootstrapDeformationResult,
    BootstrapResult,
    LibraryDeformationRegression,
    LibraryDeformationResult,
    LocalLibraryDeformationResult,
    ModelSelectionDeformationEstimator,
    ModelSelectionDeformationResult,
    PolynomialBasis,
    PolynomialDeformationRegression,
    # Deliberate compatibility re-export: a bare alias of
    # `LocalLibraryDeformationResult`, importable but no longer
    # advertised in `__all__`.
    PolynomialDeformationResult as PolynomialDeformationResult,
    degree_penalty,
    effective_sample_size,
    fit_anchored_gp_deformation,
    fit_library_deformation,
    neighbourhood_weights,
    neighbourhood_weight_matrix,
    psd_matrix_sqrt,
    solve_weighted_ridge,
    validate_psd_weight_matrix,
    weight_matrix_effective_sample_size,
    weighted_residual_rms,
)

# Metrics
from lgr.metrics.base import LagrangianMetric, get_metric, registered_metrics
from lgr.metrics.ftle import FTLEMetric
from lgr.metrics.lavd import LAVDMetric
from lgr.metrics.dra import DRAMetric
from lgr.metrics.vorticity import VorticityMetric
from lgr.metrics.cauchy_green import CauchyGreenTensor
from lgr.metrics.divergence import DivergenceMetric
from lgr.metrics.uncertainty import UncertaintyMetric

# Data ingestion
from lgr.data.ingestion import from_csv, from_parquet

# Preprocessing
from lgr.preprocessing import (
    remove_outlier_particles,
    smooth_trajectories,
    remove_stalled_particles,
    clip_to_domain,
    filter_jacobians_by_det,
    smooth_velocity_gradients,
    filter_displacement_coherence,
)

# Flows
from lgr.flows.base import FlowBase
from lgr.flows.gyre import DoubleGyre
from lgr.flows.bickley_jet import BickleyJet
from lgr.flows.abc_flow import ABCFlow
from lgr.flows.ocean import GulfStreamJet
from lgr.flows.registry import get_flow, registered_flows

# Interpolation
from lgr.interpolation.base import Interpolator
from lgr.interpolation.griddata_interp import GridDataInterpolator
from lgr.interpolation.rbf import RBFInterpolator

#: The array-first API most users need. Everything else in ``__all__`` is
#: either a building block for these or a legacy DataFrame-era entry point.
PRIMARY_API: tuple[str, ...] = (
    "TrajectoryData",
    "build_knn_neighbors",
    "fit_deformation",
    "fit_library_deformation",
    "fit_anchored_gp_deformation",
    "compute_lcs_metrics",
    "estimate_error",
)

__all__ = [
    # Core
    "Particle",
    "generate_dataframe",
    "compute_jacobians",
    "compute_metrics",
    "generate_fields",
    "TrajectoryData",
    "NeighborResult",
    "DeformationResult",
    "MetricResult",
    "ErrorResult",
    "as_trajectory_data",
    "build_knn_neighbors",
    "fit_deformation",
    "compute_lcs_metrics",
    "estimate_error",
    "trajectory_data_from_dataframe",
    "neighbors_from_dataframe",
    "fit_deformation_from_dataframe",
    # Regression
    "RegressionKernel",
    "PseudoinverseRegression",
    "GaussianKernelRegression",
    "EpanechnikovRegression",
    "LOWESSRegression",
    "GPRegression",
    "PolynomialBasis",
    "LibraryDeformationRegression",
    "LocalLibraryDeformationResult",
    "LibraryDeformationResult",
    "PolynomialDeformationRegression",
    "AnchoredGPDeformationRegression",
    "BootstrapDeformationEstimator",
    "BootstrapDeformationResult",
    "BootstrapResult",
    "ModelSelectionDeformationEstimator",
    "ModelSelectionDeformationResult",
    "fit_library_deformation",
    "fit_anchored_gp_deformation",
    "WEIGHT_KERNELS",
    "WeightSpec",
    "neighbourhood_weights",
    "neighbourhood_weight_matrix",
    "effective_sample_size",
    "weight_matrix_effective_sample_size",
    "weighted_residual_rms",
    "degree_penalty",
    "validate_psd_weight_matrix",
    "psd_matrix_sqrt",
    "solve_weighted_ridge",
    # Metrics
    "LagrangianMetric",
    "FTLEMetric",
    "LAVDMetric",
    "DRAMetric",
    "VorticityMetric",
    "CauchyGreenTensor",
    "DivergenceMetric",
    "UncertaintyMetric",
    "get_metric",
    "registered_metrics",
    # Flows
    "FlowBase",
    "DoubleGyre",
    "BickleyJet",
    "ABCFlow",
    "GulfStreamJet",
    "get_flow",
    "registered_flows",
    # Interpolation
    "Interpolator",
    "GridDataInterpolator",
    "RBFInterpolator",
    # Data ingestion
    "from_csv",
    "from_parquet",
    # Preprocessing
    "remove_outlier_particles",
    "smooth_trajectories",
    "remove_stalled_particles",
    "clip_to_domain",
    "filter_jacobians_by_det",
    "smooth_velocity_gradients",
    "filter_displacement_coherence",
]
