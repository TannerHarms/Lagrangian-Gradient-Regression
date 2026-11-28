"""Notebook-friendly summaries for generated experiment artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lgr.experiments.artifacts import load_results, save_json


def make_notebook_inputs(results: str | Path, output_dir: str | Path) -> Path:
    """Write a compact JSON summary that notebooks can load quickly."""

    result = load_results(results)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    summary = {
        "result_id": result.result_id,
        "result_npz_path": str(result.npz_path),
        "result_metadata_path": str(result.metadata_path),
        "dataset_npz_path": result.metadata.get("dataset_npz_path"),
        "arrays": {
            key: {
                "shape": list(value.shape),
                "finite_fraction": _finite_fraction(value),
            }
            for key, value in result.arrays.items()
        },
        "metadata": result.metadata,
    }
    return save_json(output / "notebook_inputs.json", summary)


def _finite_fraction(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(np.isfinite(values)))
