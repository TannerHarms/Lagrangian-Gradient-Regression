"""NPZ plus JSON artifact helpers for LGR experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class DatasetArtifact:
    """Loaded or saved experiment dataset artifact."""

    dataset_id: str
    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any]
    npz_path: Path
    metadata_path: Path


@dataclass(frozen=True)
class ResultArtifact:
    """Loaded or saved experiment result artifact."""

    result_id: str
    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any]
    npz_path: Path
    metadata_path: Path


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON document."""

    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, data: Mapping[str, Any]) -> Path:
    """Write a JSON document with stable formatting."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(_json_ready(data), f, indent=2, sort_keys=True)
        f.write("\n")
    return output


def save_dataset(
    output_dir: str | Path,
    dataset_id: str,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> DatasetArtifact:
    """Save a dataset as ``dataset_id.npz`` plus ``dataset_id.json``."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    npz_path = output / f"{dataset_id}.npz"
    metadata_path = output / f"{dataset_id}.json"
    array_dict = {key: np.asarray(value) for key, value in arrays.items()}
    np.savez_compressed(npz_path, **array_dict)
    saved_metadata = {
        **dict(metadata),
        "dataset_id": dataset_id,
        "npz_path": str(npz_path),
    }
    save_json(metadata_path, saved_metadata)
    return DatasetArtifact(
        dataset_id=dataset_id,
        arrays=array_dict,
        metadata=saved_metadata,
        npz_path=npz_path,
        metadata_path=metadata_path,
    )


def load_dataset(path: str | Path) -> DatasetArtifact:
    """Load a dataset artifact from an NPZ path or its metadata JSON path."""

    npz_path, metadata_path = _paired_paths(path)
    metadata = load_json(metadata_path)
    with np.load(npz_path) as data:
        arrays = {key: data[key] for key in data.files}
    return DatasetArtifact(
        dataset_id=str(metadata.get("dataset_id", npz_path.stem)),
        arrays=arrays,
        metadata=metadata,
        npz_path=npz_path,
        metadata_path=metadata_path,
    )


def save_results(
    output_dir: str | Path,
    result_id: str,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> ResultArtifact:
    """Save experiment results as ``result_id.npz`` plus ``result_id.json``."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    npz_path = output / f"{result_id}.npz"
    metadata_path = output / f"{result_id}.json"
    array_dict = {key: np.asarray(value) for key, value in arrays.items()}
    np.savez_compressed(npz_path, **array_dict)
    saved_metadata = {
        **dict(metadata),
        "result_id": result_id,
        "npz_path": str(npz_path),
    }
    save_json(metadata_path, saved_metadata)
    return ResultArtifact(
        result_id=result_id,
        arrays=array_dict,
        metadata=saved_metadata,
        npz_path=npz_path,
        metadata_path=metadata_path,
    )


def load_results(path: str | Path) -> ResultArtifact:
    """Load a result artifact from an NPZ path or metadata JSON path."""

    npz_path, metadata_path = _paired_paths(path)
    metadata = load_json(metadata_path)
    with np.load(npz_path) as data:
        arrays = {key: data[key] for key in data.files}
    return ResultArtifact(
        result_id=str(metadata.get("result_id", npz_path.stem)),
        arrays=arrays,
        metadata=metadata,
        npz_path=npz_path,
        metadata_path=metadata_path,
    )


def _paired_paths(path: str | Path) -> tuple[Path, Path]:
    artifact_path = Path(path)
    if artifact_path.suffix == ".npz":
        return artifact_path, artifact_path.with_suffix(".json")
    if artifact_path.suffix == ".json":
        return artifact_path.with_suffix(".npz"), artifact_path
    raise ValueError("artifact path must end in .npz or .json")


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value
