"""Experiment helpers for LGR dataset generation, evaluation, and figures."""

from lgr.experiments.artifacts import (
    DatasetArtifact,
    ResultArtifact,
    load_dataset,
    load_json,
    load_results,
    save_dataset,
    save_json,
    save_results,
)
from lgr.experiments.datasets import generate_dataset_from_config
from lgr.experiments.evaluate import run_lgr_experiment_from_config
from lgr.experiments.figures import make_figures_from_config
from lgr.experiments.notebooks import make_notebook_inputs
from lgr.experiments.double_gyre_benchmark import (
    run_double_gyre_composed_benchmark,
    run_double_gyre_composed_dt_sweep_benchmark,
    run_double_gyre_local_benchmark,
    run_double_gyre_seed_sweep_benchmark,
)
from lgr.experiments.nonlinear_benchmark import run_nonlinear_order_benchmark

__all__ = [
    "DatasetArtifact",
    "ResultArtifact",
    "generate_dataset_from_config",
    "load_dataset",
    "load_json",
    "load_results",
    "make_figures_from_config",
    "make_notebook_inputs",
    "run_double_gyre_composed_benchmark",
    "run_double_gyre_composed_dt_sweep_benchmark",
    "run_double_gyre_local_benchmark",
    "run_double_gyre_seed_sweep_benchmark",
    "run_lgr_experiment_from_config",
    "run_nonlinear_order_benchmark",
    "save_dataset",
    "save_json",
    "save_results",
]
