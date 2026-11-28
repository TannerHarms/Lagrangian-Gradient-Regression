"""Experimental LGR APIs.

Interfaces in this namespace are provisional research surfaces. They may change
between releases while the mathematical and workflow conventions are validated.
"""

from lgr.experimental.bootstrap import (
    BootstrapDeformationEstimator,
    BootstrapDeformationResult,
    BootstrapResult,
)
from lgr.experimental.regression import (
    AnchoredGPDeformationRegression,
    LibraryDeformationRegression,
    LibraryDeformationResult,
    LocalBasis,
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
    "AnchoredGPDeformationRegression",
    "BootstrapDeformationEstimator",
    "BootstrapDeformationResult",
    "BootstrapResult",
    "LibraryDeformationRegression",
    "LibraryDeformationResult",
    "LocalBasis",
    "LocalLibraryDeformationResult",
    "ModelSelectionDeformationEstimator",
    "ModelSelectionDeformationResult",
    "PolynomialBasis",
    "PolynomialDeformationRegression",
    "PolynomialDeformationResult",
    "fit_anchored_gp_deformation",
    "fit_library_deformation",
]
