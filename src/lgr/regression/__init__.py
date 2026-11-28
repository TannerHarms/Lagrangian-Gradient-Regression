"""Regression subpackage — kernel-weighted Jacobian estimation strategies."""

from lgr.regression import jets
from lgr.regression.base import RegressionKernel, solve_weighted_ridge
from lgr.regression.epanechnikov import EpanechnikovRegression
from lgr.regression.gaussian import GaussianKernelRegression
from lgr.regression.gpr import GPRegression
from lgr.regression.lowess import LOWESSRegression
from lgr.regression.pseudoinverse import PseudoinverseRegression
from lgr.regression.weights import (
    WEIGHT_KERNELS,
    WeightSpec,
    degree_penalty,
    effective_sample_size,
    neighbourhood_weight_matrix,
    neighbourhood_weights,
    psd_matrix_sqrt,
    validate_psd_weight_matrix,
    weight_matrix_effective_sample_size,
    weighted_residual_rms,
)
from lgr.experimental.bootstrap import (
    BootstrapDeformationEstimator,
    BootstrapDeformationResult,
    BootstrapResult,
)
from lgr.experimental.regression import (
    AnchoredGPDeformationRegression,
    LibraryDeformationRegression,
    LibraryDeformationResult,
    LocalLibraryDeformationResult,
    ModelSelectionDeformationEstimator,
    ModelSelectionDeformationResult,
    PolynomialBasis,
    PolynomialDeformationRegression,
    PolynomialDeformationResult,
    fit_anchored_gp_deformation,
    fit_library_deformation,
)

__all__ = [
    "jets",
    "RegressionKernel",
    "solve_weighted_ridge",
    "WEIGHT_KERNELS",
    "WeightSpec",
    "neighbourhood_weights",
    "neighbourhood_weight_matrix",
    "effective_sample_size",
    "weight_matrix_effective_sample_size",
    "weighted_residual_rms",
    "validate_psd_weight_matrix",
    "psd_matrix_sqrt",
    "degree_penalty",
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
    "PolynomialDeformationResult",
    "AnchoredGPDeformationRegression",
    "BootstrapDeformationEstimator",
    "BootstrapDeformationResult",
    "BootstrapResult",
    "ModelSelectionDeformationEstimator",
    "ModelSelectionDeformationResult",
    "fit_library_deformation",
    "fit_anchored_gp_deformation",
]
