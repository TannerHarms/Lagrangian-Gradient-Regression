"""
Data acquisition — load Lagrangian drifter data or gridded ocean velocity
fields from remote (or local) sources.

Submodules
----------
base
    ``OceanDataSource`` abstract base class.
erddap
    NOAA Global Drifter Program via ERDDAP (returns ``Particle`` objects).
gridded
    Gridded velocity fields (e.g. OSCAR, CMEMS) via *xarray* / OPeNDAP.
ingestion
    Generic CSV / Parquet → ``Particle`` factories.
"""

from lgr.data.base import OceanDataSource
from lgr.data.erddap import ERDDAPDrifterSource
from lgr.data.gridded import GriddedVelocityField
from lgr.data.ingestion import from_csv, from_parquet

__all__ = [
    "OceanDataSource",
    "ERDDAPDrifterSource",
    "GriddedVelocityField",
    "from_csv",
    "from_parquet",
]
