"""Dataset generation for LGR experiments."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from lgr.data.gridded import GriddedVelocityField
from lgr.experiments.artifacts import DatasetArtifact, load_json, save_dataset
from lgr.experimental.regression import PolynomialBasis
from lgr.flows.abc_flow import ABCFlow
from lgr.flows.bickley_jet import BickleyJet
from lgr.flows.gyre import DoubleGyre

_OCEAN_CASES = {
    "gridded_velocity",
    "hycom",
    "ocean",
    "ocean_flow",
    "ocean_gridded",
    "oscar",
}
_POLYNOMIAL_MAP_CASES = {
    "nonlinear_polynomial",
    "polynomial2d",
    "polynomial3d",
    "polynomial_map",
}
_SYNTHETIC_LPT_CASES = {
    "synthetic_lpt",
    "lpt_synthetic",
    "synthetic_lpt_trajectories",
}
_LPT_IMPORT_CASES = {
    "lpt_import",
    "real_lpt",
    "experimental_lpt",
}


def generate_dataset_from_config(
    config: Mapping[str, Any] | str | Path,
    output_dir: str | Path,
) -> DatasetArtifact:
    """Generate a trajectory dataset from a JSON-compatible config."""

    cfg = load_json(config) if isinstance(config, str | Path) else dict(config)
    start = time.perf_counter()
    case = str(cfg.get("flow", cfg.get("case"))).lower()
    layout = _normalize_layout(str(cfg.get("mode", cfg.get("layout", "gridded"))))
    seed = int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)

    requested_particles = int(
        cfg.get("n_particles", cfg.get("particle_count", _tier_particle_count(cfg.get("tier"))))
    )
    metadata_domain = None
    metadata_periodic = None

    extra_arrays: dict[str, np.ndarray] = {}
    extra_metadata: dict[str, Any] = {}

    if case in _LPT_IMPORT_CASES:
        (
            positions,
            times,
            observed_mask,
            initial_conditions,
            extra_arrays,
            extra_metadata,
        ) = _import_lpt_long_format(cfg)
        metadata_domain = cfg.get("domain")
        metadata_periodic = cfg.get("periodic")
        category = "lpt"
    elif case in _SYNTHETIC_LPT_CASES:
        (
            positions,
            times,
            observed_mask,
            initial_conditions,
            metadata_domain,
            metadata_periodic,
            extra_arrays,
            extra_metadata,
        ) = _synthetic_lpt_positions(cfg, layout, requested_particles, rng)
        category = "synthetic_lpt"
    elif case == "double_gyre":
        times = _time_vector_from_config(cfg)
        flow = DoubleGyre(parameters=cfg.get("flow_parameters"))
        metadata_domain = (flow.domain or {}).get("domain")
        metadata_periodic = (flow.domain or {}).get("periodic")
        initial_conditions = _initial_conditions_from_ranges(
            layout,
            requested_particles,
            ranges=_flow_domain_ranges(flow),
            rng=rng,
        )
        positions = _integrate_flow(flow, initial_conditions, times, cfg)
        category = "analytic2d"
    elif case == "bickley_jet":
        times = _time_vector_from_config(cfg)
        flow = BickleyJet(parameters=cfg.get("flow_parameters"), nondimensional=True)
        metadata_domain = (flow.domain or {}).get("domain")
        metadata_periodic = (flow.domain or {}).get("periodic")
        ext = flow.domain["extents"]
        initial_conditions = _initial_conditions_from_ranges(
            layout,
            requested_particles,
            ranges=((0.0, float(ext["Lx"])), (-float(ext["Ly"]), float(ext["Ly"]))),
            rng=rng,
        )
        positions = _integrate_flow(flow, initial_conditions, times, cfg)
        category = "analytic2d"
    elif case == "abc_flow":
        times = _time_vector_from_config(cfg)
        flow = ABCFlow(parameters=cfg.get("flow_parameters"))
        metadata_domain = (flow.domain or {}).get("domain")
        metadata_periodic = (flow.domain or {}).get("periodic")
        initial_conditions = _initial_conditions_from_ranges(
            layout,
            requested_particles,
            ranges=_flow_domain_ranges(flow),
            rng=rng,
        )
        positions = _integrate_flow(flow, initial_conditions, times, cfg)
        category = "analytic3d"
    elif case == "linear3d":
        times = _time_vector_from_config(cfg)
        flow = None
        initial_conditions = _initial_conditions_from_ranges(
            layout,
            requested_particles,
            ranges=((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            rng=rng,
        )
        positions, reference_gradient = _linear3d_positions(initial_conditions, len(times))
        category = "analytic3d"
    elif case in _POLYNOMIAL_MAP_CASES:
        times = _time_vector_from_config(cfg)
        flow = None
        dim = _polynomial_map_dim(case, cfg)
        order = int(cfg.get("polynomial_order", cfg.get("order", 2)))
        if order < 1:
            raise ValueError("polynomial_order must be at least 1")
        polynomial_ranges = _polynomial_domain_ranges(cfg, dim)
        metadata_domain = [list(pair) for pair in polynomial_ranges]
        metadata_periodic = [False] * dim
        initial_conditions = _initial_conditions_from_ranges(
            layout,
            requested_particles,
            ranges=polynomial_ranges,
            rng=rng,
        )
        positions, reference = _polynomial_map_positions(
            initial_conditions,
            times,
            order=order,
            cfg=cfg,
        )
        category = f"synthetic{dim}d"
    elif case in _OCEAN_CASES:
        flow = _gridded_velocity_field_from_config(cfg)
        metadata_domain = (flow.domain or {}).get("domain")
        metadata_periodic = (flow.domain or {}).get("periodic")
        times = _time_vector_from_config(
            cfg,
            default_time_span=tuple(flow.domain["time"]),
        )
        initial_conditions = _initial_conditions_from_ranges(
            layout,
            requested_particles,
            ranges=_flow_domain_ranges(flow),
            rng=rng,
        )
        positions = _integrate_flow(flow, initial_conditions, times, cfg)
        category = "ocean2d"
    else:
        raise ValueError(f"unsupported dataset case: {case!r}")

    if case not in _LPT_IMPORT_CASES and case not in _SYNTHETIC_LPT_CASES:
        observed_mask = np.all(np.isfinite(positions), axis=2)
        positions, observed_mask = _apply_noise_and_dropout(positions, observed_mask, cfg, rng)
    arrays = {
        "positions": positions,
        "times": times,
        "observed_mask": observed_mask,
        "initial_conditions": initial_conditions,
        **extra_arrays,
    }
    if case == "linear3d":
        arrays["reference_gradient"] = reference_gradient
    if case in _POLYNOMIAL_MAP_CASES:
        arrays["reference_terms"] = reference["terms"]
        arrays["reference_coefficients"] = reference["coefficients"]
        arrays["reference_gradient"] = reference["gradient"]
        if reference["hessian"] is not None:
            arrays["reference_hessian"] = reference["hessian"]

    dataset_id = str(
        cfg.get(
            "dataset_id",
            f"{category}_{case}_{layout}_{cfg.get('tier', 'custom')}_seed{seed}",
        )
    )
    metadata = {
        "artifact_type": "dataset",
        "category": cfg.get("category", category),
        "case": case,
        "layout": layout,
        "mode": layout,
        "tier": cfg.get("tier", "custom"),
        "seed": seed,
        "requested_particle_count": requested_particles,
        "requested_particle_count_semantics": (
            "tracers_along_long_axis" if layout == "grid" else "total_tracers"
        ),
        "particle_count": int(positions.shape[0]),
        "time_count": int(positions.shape[1]),
        "time_step": _constant_time_step(times),
        "dim": int(positions.shape[2]),
        "time_span": [float(times[0]), float(times[-1])],
        "flow_parameters": cfg.get("flow_parameters"),
        "polynomial_order": int(cfg.get("polynomial_order", cfg.get("order", 1)))
        if case in _POLYNOMIAL_MAP_CASES
        else None,
        "polynomial_map": cfg.get("map", cfg.get("polynomial_map")),
        "domain": metadata_domain,
        "periodic": metadata_periodic,
        "source": cfg.get("source"),
        "noise": cfg.get("noise", {}),
        "dropout": cfg.get("dropout", {}),
        **extra_metadata,
        "runtime_seconds": time.perf_counter() - start,
    }
    return save_dataset(output_dir, dataset_id, arrays, metadata)


def _time_vector_from_config(
    cfg: Mapping[str, Any],
    *,
    default_time_span: tuple[float, float] | None = None,
) -> np.ndarray:
    time_span = cfg.get("time_span", default_time_span or [0.0, 1.0])
    start = float(time_span[0])
    end = float(time_span[1])
    if "time_step" in cfg:
        dt = float(cfg["time_step"])
        if dt <= 0:
            raise ValueError("time_step must be positive")
        n_steps = int(np.floor((end - start) / dt + 1e-12))
        times = start + dt * np.arange(n_steps + 1)
        if times[-1] < end - 1e-10:
            times = np.append(times, end)
        else:
            times[-1] = end
        return times.astype(float)

    time_count = int(cfg.get("time_count", _tier_time_count(cfg.get("tier"))))
    if time_count < 2:
        raise ValueError("time_count must be at least 2")
    return np.linspace(start, end, time_count)


def _constant_time_step(times: np.ndarray) -> float | None:
    if times.size < 2:
        return None
    dt = np.diff(times)
    if np.allclose(dt, dt[0], rtol=1e-10, atol=1e-12):
        return float(dt[0])
    return None


def _integrate_flow(flow, initial_conditions: np.ndarray, times: np.ndarray, cfg) -> np.ndarray:
    solver = dict(cfg.get("integrator", {}))
    backend = str(solver.pop("backend", "scipy")).lower()
    dtype = solver.pop("dtype", None)
    wrap_periodic = bool(solver.pop("wrap_periodic", _flow_has_periodic_axes(flow)))
    if backend == "jax":
        from lgr.flows.jax_backend import integrate_trajectories_jax

        return integrate_trajectories_jax(
            flow,
            initial_conditions,
            times,
            substeps_per_interval=int(solver.pop("substeps_per_interval", 1)),
            batch_size=solver.pop("batch_size", None),
            dtype=dtype or "float32",
            wrap_periodic=wrap_periodic,
        )
    if backend != "scipy":
        raise ValueError(f"unsupported trajectory integrator backend: {backend!r}")

    solver.setdefault("n_jobs", 1)
    solver.setdefault("rtol", 1e-7)
    solver.setdefault("atol", 1e-9)
    positions = flow.integrate_trajectories(
        initial_conditions,
        times,
        wrap_periodic=wrap_periodic,
        **solver,
    )
    return positions.astype(dtype, copy=False) if dtype is not None else positions


def _flow_has_periodic_axes(flow) -> bool:
    domain = flow.domain or {}
    return any(bool(flag) for flag in domain.get("periodic", []))


def _normalize_layout(layout: str) -> str:
    key = layout.strip().lower().replace("-", "_")
    if key in {"grid", "gridded"}:
        return "grid"
    if key in {"random", "uniform_random", "uniform"}:
        return "random"
    raise ValueError(f"unsupported layout/mode: {layout!r}")


def _flow_domain_ranges(flow) -> tuple[tuple[float, float], ...]:
    domain = flow.domain or {}
    if "domain" not in domain:
        raise ValueError(f"flow {flow.name!r} does not define a bounded domain")
    return tuple((float(low), float(high)) for low, high in domain["domain"])


def _gridded_velocity_field_from_config(cfg: Mapping[str, Any]) -> GriddedVelocityField:
    source_cfg = cfg.get("source", {})
    if isinstance(source_cfg, str):
        source_cfg = {"kind": source_cfg}
    if not isinstance(source_cfg, Mapping):
        raise ValueError("ocean/gridded dataset source must be a mapping or string")

    case_kind = str(cfg.get("flow", cfg.get("case", "hycom"))).lower()
    default_kind = case_kind if case_kind in {"hycom", "oscar"} else "hycom"
    kind = str(source_cfg.get("kind", source_cfg.get("type", default_kind))).lower()
    lon_range = _optional_float_pair(source_cfg.get("lon_range", cfg.get("lon_range")))
    lat_range = _optional_float_pair(source_cfg.get("lat_range", cfg.get("lat_range")))
    time_range = _optional_str_pair(source_cfg.get("time_range", cfg.get("source_time_range")))

    if kind == "hycom":
        return GriddedVelocityField.from_hycom(
            lon_range=lon_range or (-80.0, -65.0),
            lat_range=lat_range or (25.0, 40.0),
            time_range=time_range or ("2020-01-01", "2020-04-10"),
            erddap_url=str(
                source_cfg.get(
                    "erddap_url",
                    "https://www.ncei.noaa.gov/erddap/griddap/Hycom_sfc_3d",
                )
            ),
        )

    if kind == "oscar":
        return GriddedVelocityField.from_oscar(
            lon_range=lon_range or (-80.0, -65.0),
            lat_range=lat_range or (25.0, 40.0),
            time_range=time_range or ("2020-01-01", "2020-04-10"),
            erddap_url=str(
                source_cfg.get(
                    "erddap_url",
                    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/jplOscar_LonPM180",
                )
            ),
        )

    if kind in {"opendap", "netcdf", "local", "file"}:
        url = source_cfg.get("url", source_cfg.get("path"))
        if url is None:
            raise ValueError("local/opendap gridded velocity source requires 'url' or 'path'")
        return GriddedVelocityField.from_opendap(
            str(url),
            u_var=str(source_cfg.get("u_var", "u")),
            v_var=str(source_cfg.get("v_var", "v")),
            lon_var=str(source_cfg.get("lon_var", "longitude")),
            lat_var=str(source_cfg.get("lat_var", "latitude")),
            time_var=str(source_cfg.get("time_var", "time")),
            lon_range=lon_range,
            lat_range=lat_range,
            time_range=time_range,
            depth_idx=source_cfg.get("depth_idx", 0),
        )

    if kind in {"synthetic", "synthetic_eddy"}:
        return _synthetic_ocean_field(source_cfg, cfg)

    raise ValueError(f"unsupported ocean/gridded source kind: {kind!r}")


def _synthetic_ocean_field(
    source_cfg: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> GriddedVelocityField:
    lon_range = _optional_float_pair(source_cfg.get("lon_range", cfg.get("lon_range"))) or (
        -80.0,
        -65.0,
    )
    lat_range = _optional_float_pair(source_cfg.get("lat_range", cfg.get("lat_range"))) or (
        25.0,
        40.0,
    )
    time_span = _optional_float_pair(source_cfg.get("time_span", cfg.get("time_span"))) or (
        0.0,
        10.0,
    )
    lon_count = int(source_cfg.get("lon_count", 64))
    lat_count = int(source_cfg.get("lat_count", 64))
    time_count = int(source_cfg.get("time_count", 21))
    speed = float(source_cfg.get("speed", 0.25))

    lon = np.linspace(lon_range[0], lon_range[1], lon_count)
    lat = np.linspace(lat_range[0], lat_range[1], lat_count)
    field_times = np.linspace(time_span[0], time_span[1], time_count)
    lon_grid, lat_grid = np.meshgrid(lon, lat, indexing="xy")
    lon_phase = 2.0 * np.pi * (lon_grid - lon_range[0]) / (lon_range[1] - lon_range[0])
    lat_phase = 2.0 * np.pi * (lat_grid - lat_range[0]) / (lat_range[1] - lat_range[0])

    u = np.empty((time_count, lat_count, lon_count), dtype=float)
    v = np.empty_like(u)
    for i, t in enumerate(field_times):
        phase = 2.0 * np.pi * (t - field_times[0]) / max(field_times[-1] - field_times[0], 1e-12)
        u[i] = speed * np.sin(lat_phase) * np.cos(lon_phase + phase)
        v[i] = -speed * np.cos(lat_phase) * np.sin(lon_phase + phase)

    return GriddedVelocityField(
        lon=lon,
        lat=lat,
        time=field_times,
        u_data=u,
        v_data=v,
        time_units="days since synthetic start",
        source="synthetic_eddy",
    )


def _synthetic_lpt_positions(
    cfg: Mapping[str, Any],
    layout: str,
    requested_particles: int,
    rng: np.random.Generator,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Any,
    Any,
    dict[str, np.ndarray],
    dict[str, Any],
]:
    lpt_cfg = dict(cfg.get("lpt", {}))
    flow_case = str(
        cfg.get("base_flow", lpt_cfg.get("flow", cfg.get("lpt_flow", "double_gyre")))
    ).lower()
    times = _time_vector_from_config(cfg)
    if flow_case == "double_gyre":
        flow = DoubleGyre(parameters=cfg.get("flow_parameters"))
        ranges = _flow_domain_ranges(flow)
        category_dim = 2
    elif flow_case == "abc_flow":
        flow = ABCFlow(parameters=cfg.get("flow_parameters"))
        ranges = _flow_domain_ranges(flow)
        category_dim = 3
    else:
        raise ValueError("synthetic LPT supports base_flow 'double_gyre' or 'abc_flow'")

    initial_conditions = _lpt_initial_conditions(
        layout,
        requested_particles,
        ranges=ranges,
        rng=rng,
        cfg=lpt_cfg,
    )
    if initial_conditions.shape[1] != category_dim:
        raise ValueError("synthetic LPT initial-condition dimension mismatch")
    clean_positions = _integrate_flow(flow, initial_conditions, times, cfg)
    observed_mask = np.all(np.isfinite(clean_positions), axis=2)
    positions, observed_mask = _apply_noise_and_dropout(
        clean_positions,
        observed_mask,
        cfg,
        rng,
    )
    positions, observed_mask, quality_flag = _apply_lpt_tracking_artifacts(
        positions,
        observed_mask,
        lpt_cfg,
        rng,
    )

    extra_arrays: dict[str, np.ndarray] = {
        "true_positions": clean_positions,
        "quality_flag": quality_flag,
    }
    if bool(lpt_cfg.get("include_velocity", cfg.get("include_velocity", False))):
        extra_arrays["velocity"] = _finite_difference_velocity(positions, times, observed_mask)

    domain = (flow.domain or {}).get("domain")
    periodic = (flow.domain or {}).get("periodic")
    metadata = {
        "lpt": {
            "synthetic": True,
            "base_flow": flow_case,
            "artifacts": {
                "position_jitter_std": float(lpt_cfg.get("position_jitter_std", 0.0)),
                "detection_dropout_probability": float(
                    lpt_cfg.get("detection_dropout_probability", 0.0)
                ),
                "fragmentation_probability": float(
                    lpt_cfg.get("fragmentation_probability", 0.0)
                ),
                "finite_observation_windows": bool(
                    lpt_cfg.get("finite_observation_windows", False)
                ),
                "nonuniform_seeding": bool(lpt_cfg.get("nonuniform_seeding", False)),
            },
        },
    }
    return (
        positions,
        times,
        observed_mask,
        initial_conditions,
        domain,
        periodic,
        extra_arrays,
        metadata,
    )


def _lpt_initial_conditions(
    layout: str,
    requested_particles: int,
    *,
    ranges: tuple[tuple[float, float], ...],
    rng: np.random.Generator,
    cfg: Mapping[str, Any],
) -> np.ndarray:
    if not bool(cfg.get("nonuniform_seeding", False)):
        return _initial_conditions_from_ranges(
            layout,
            requested_particles,
            ranges=ranges,
            rng=rng,
        )

    cluster_fraction = float(cfg.get("cluster_fraction", 0.65))
    cluster_fraction = min(max(cluster_fraction, 0.0), 1.0)
    clustered_count = int(round(cluster_fraction * requested_particles))
    background_count = requested_particles - clustered_count
    centers = np.asarray(
        cfg.get("cluster_centers", [[0.5 * (low + high) for low, high in ranges]]),
        dtype=float,
    )
    if centers.ndim != 2 or centers.shape[1] != len(ranges):
        raise ValueError("LPT cluster_centers must have shape (n_clusters, dim)")
    widths = np.asarray([high - low for low, high in ranges], dtype=float)
    cluster_std = float(cfg.get("cluster_std_fraction", 0.08)) * widths
    cluster_ids = rng.integers(0, centers.shape[0], size=clustered_count)
    clustered = centers[cluster_ids] + rng.normal(
        0.0,
        cluster_std[None, :],
        size=(clustered_count, len(ranges)),
    )
    background = (
        _initial_conditions_from_ranges(
            "random",
            background_count,
            ranges=ranges,
            rng=rng,
        )
        if background_count
        else np.empty((0, len(ranges)), dtype=float)
    )
    points = np.vstack([clustered, background])
    for axis, (low, high) in enumerate(ranges):
        points[:, axis] = np.clip(points[:, axis], low, high)
    rng.shuffle(points, axis=0)
    return points


def _apply_lpt_tracking_artifacts(
    positions: np.ndarray,
    observed_mask: np.ndarray,
    cfg: Mapping[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    output = positions.copy()
    mask = observed_mask.copy()
    quality = np.full(mask.shape, "observed", dtype="<U16")

    jitter = float(cfg.get("position_jitter_std", 0.0))
    if jitter > 0.0:
        output = output + rng.normal(0.0, jitter, size=output.shape)

    dropout = float(cfg.get("detection_dropout_probability", 0.0))
    if dropout > 0.0:
        drop = rng.random(mask.shape) < dropout
        if bool(cfg.get("keep_endpoints", True)):
            drop[:, 0] = False
            drop[:, -1] = False
        quality[drop] = "dropout"
        mask &= ~drop

    if bool(cfg.get("finite_observation_windows", False)) and mask.shape[1] > 2:
        min_fraction = float(cfg.get("min_window_fraction", 0.5))
        min_len = max(2, int(round(min_fraction * mask.shape[1])))
        for particle_idx in range(mask.shape[0]):
            length = int(rng.integers(min_len, mask.shape[1] + 1))
            start = int(rng.integers(0, mask.shape[1] - length + 1))
            window = np.zeros(mask.shape[1], dtype=bool)
            window[start : start + length] = True
            quality[particle_idx, mask[particle_idx] & ~window] = "windowed"
            mask[particle_idx] &= window

    fragmentation = float(cfg.get("fragmentation_probability", 0.0))
    if fragmentation > 0.0 and mask.shape[1] > 2:
        max_gap = int(cfg.get("max_fragment_gap", 2))
        max_gap = max(1, max_gap)
        for particle_idx in range(mask.shape[0]):
            for time_idx in range(1, mask.shape[1] - 1):
                if rng.random() >= fragmentation:
                    continue
                gap = int(rng.integers(1, max_gap + 1))
                end = min(mask.shape[1] - 1, time_idx + gap)
                quality[particle_idx, time_idx:end] = "fragment"
                mask[particle_idx, time_idx:end] = False

    output[~mask] = np.nan
    quality[~mask & (quality == "observed")] = "missing"
    return output, mask, quality


def _finite_difference_velocity(
    positions: np.ndarray,
    times: np.ndarray,
    observed_mask: np.ndarray,
) -> np.ndarray:
    velocity = np.full_like(positions, np.nan, dtype=float)
    for time_idx in range(times.size):
        if time_idx == 0:
            left, right = 0, 1
        elif time_idx == times.size - 1:
            left, right = times.size - 2, times.size - 1
        else:
            left, right = time_idx - 1, time_idx + 1
        dt = float(times[right] - times[left])
        if dt <= 0.0:
            continue
        valid = observed_mask[:, left] & observed_mask[:, right]
        velocity[valid, time_idx, :] = (positions[valid, right, :] - positions[valid, left, :]) / dt
    return velocity


def _import_lpt_long_format(
    cfg: Mapping[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, Any],
]:
    source = cfg.get("source", cfg.get("path"))
    if source is None:
        raise ValueError("LPT import requires a source/path")
    path = Path(source)
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(path)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        table = pd.read_parquet(path)
    else:
        raise ValueError("LPT import source must be CSV or parquet")
    return _lpt_long_format_arrays(table, cfg)


def _lpt_long_format_arrays(
    table: pd.DataFrame,
    cfg: Mapping[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, Any],
]:
    columns = {
        "particle_id": "particle_id",
        "time": "time",
        "x": "x",
        "y": "y",
        "z": "z",
        "u": "u",
        "v": "v",
        "w": "w",
        "observed_mask": "observed_mask",
        "quality_flag": "quality_flag",
        **dict(cfg.get("columns", {})),
    }
    for key in ("particle_id", "time", "x", "y"):
        if columns[key] not in table.columns:
            raise ValueError(f"LPT import requires column {columns[key]!r}")
    has_z = columns["z"] in table.columns
    dim = 3 if has_z else 2
    pos_cols = [columns["x"], columns["y"]] + ([columns["z"]] if has_z else [])
    vel_cols = [columns["u"], columns["v"]] + ([columns["w"]] if has_z else [])
    has_velocity = all(col in table.columns for col in vel_cols)

    particle_ids = np.asarray(sorted(table[columns["particle_id"]].unique()))
    times = np.asarray(sorted(table[columns["time"]].unique()), dtype=float)
    id_index = {value: idx for idx, value in enumerate(particle_ids)}
    time_index = {value: idx for idx, value in enumerate(times)}

    positions = np.full((particle_ids.size, times.size, dim), np.nan, dtype=float)
    observed = np.zeros((particle_ids.size, times.size), dtype=bool)
    velocity = np.full_like(positions, np.nan, dtype=float) if has_velocity else None
    quality = np.full((particle_ids.size, times.size), "missing", dtype="<U32")

    for _, row in table.iterrows():
        pidx = id_index[row[columns["particle_id"]]]
        tidx = time_index[row[columns["time"]]]
        pos = row[pos_cols].to_numpy(dtype=float)
        row_observed = bool(row[columns["observed_mask"]]) if columns["observed_mask"] in table.columns else True
        row_observed = row_observed and bool(np.all(np.isfinite(pos)))
        positions[pidx, tidx, :] = pos if row_observed else np.nan
        observed[pidx, tidx] = row_observed
        if velocity is not None:
            velocity[pidx, tidx, :] = row[vel_cols].to_numpy(dtype=float)
        if columns["quality_flag"] in table.columns:
            quality[pidx, tidx] = str(row[columns["quality_flag"]])
        elif row_observed:
            quality[pidx, tidx] = "observed"

    initial_conditions = np.full((particle_ids.size, dim), np.nan, dtype=float)
    for particle_idx in range(particle_ids.size):
        valid_times = np.where(observed[particle_idx])[0]
        if valid_times.size:
            initial_conditions[particle_idx] = positions[particle_idx, valid_times[0], :]

    extra_arrays: dict[str, np.ndarray] = {
        "particle_id": particle_ids.astype(str),
        "quality_flag": quality,
    }
    if velocity is not None:
        extra_arrays["velocity"] = velocity
    metadata = {
        "lpt": {
            "synthetic": False,
            "schema": "particle_id,time,x,y[,z,u,v,w,observed_mask,quality_flag]",
            "source": str(cfg.get("source", cfg.get("path"))),
            "particle_ids": particle_ids.astype(str).tolist(),
        },
    }
    return positions, times, observed, initial_conditions, extra_arrays, metadata


def _optional_float_pair(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError("range values must contain exactly two entries")
    return (float(value[0]), float(value[1]))


def _optional_str_pair(value: Any) -> tuple[str, str] | None:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError("range values must contain exactly two entries")
    return (str(value[0]), str(value[1]))


def _initial_conditions_from_ranges(
    layout: str,
    requested_particles: int,
    *,
    ranges: tuple[tuple[float, float], ...],
    rng: np.random.Generator,
) -> np.ndarray:
    if requested_particles < 1:
        raise ValueError("n_particles/particle_count must be positive")
    if layout == "random":
        return np.column_stack([
            rng.uniform(low, high, size=requested_particles)
            for low, high in ranges
        ])
    if layout != "grid":
        raise ValueError(f"unsupported layout: {layout!r}")

    widths = np.array([high - low for low, high in ranges], dtype=float)
    if np.any(widths <= 0):
        raise ValueError("all domain ranges must have positive width")
    long_axis = int(np.argmax(widths))
    counts = np.maximum(
        2,
        np.rint(requested_particles * widths / widths[long_axis]).astype(int),
    )
    counts[long_axis] = requested_particles
    vectors = [
        np.linspace(low, high, int(count))
        for (low, high), count in zip(ranges, counts)
    ]
    mesh = np.meshgrid(*vectors, indexing="ij")
    return np.column_stack([axis_values.ravel() for axis_values in mesh])


def _polynomial_map_dim(case: str, cfg: Mapping[str, Any]) -> int:
    if "dim" in cfg:
        dim = int(cfg["dim"])
    elif case == "polynomial3d":
        dim = 3
    else:
        dim = 2
    if dim < 1:
        raise ValueError("polynomial map dim must be at least 1")
    return dim


def _polynomial_domain_ranges(
    cfg: Mapping[str, Any],
    dim: int,
) -> tuple[tuple[float, float], ...]:
    domain = cfg.get("domain", cfg.get("ranges"))
    if domain is None:
        return tuple((-0.75, 0.75) for _ in range(dim))
    if len(domain) != dim:
        raise ValueError("polynomial map domain must contain one range per dimension")
    ranges = tuple((float(pair[0]), float(pair[1])) for pair in domain)
    if any(high <= low for low, high in ranges):
        raise ValueError("polynomial map domain ranges must have positive width")
    return ranges


def _polynomial_map_positions(
    initial_conditions: np.ndarray,
    times: np.ndarray,
    *,
    order: int,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray | None]]:
    dim = initial_conditions.shape[1]
    basis = PolynomialBasis(order=order, dim=dim, include_intercept=True)
    terms = basis.terms
    identity_coefficients = _identity_polynomial_coefficients(terms, dim)
    final_coefficients = identity_coefficients.copy()
    map_cfg = cfg.get("map", cfg.get("polynomial_map", {}))
    if map_cfg is None:
        map_cfg = {}
    if not isinstance(map_cfg, Mapping):
        raise ValueError("polynomial map configuration must be a mapping")

    final_coefficients[:, _term_index(terms, tuple(0 for _ in range(dim)))] = (
        _polynomial_translation(map_cfg, dim)
    )
    linear = _polynomial_linear_map(map_cfg, dim)
    for axis in range(dim):
        final_coefficients[:, _term_index(terms, _unit_term(dim, axis))] = linear[:, axis]

    explicit_terms = map_cfg.get(
        "terms",
        map_cfg.get("term_coefficients", map_cfg.get("higher_order_terms")),
    )
    generate_default_terms = bool(
        map_cfg.get("generate_default_terms", explicit_terms is None)
    )
    if generate_default_terms:
        scale = float(map_cfg.get("higher_order_scale", cfg.get("higher_order_scale", 0.035)))
        _fill_default_higher_order_coefficients(final_coefficients, terms, scale)
    if explicit_terms is not None:
        _apply_explicit_polynomial_terms(final_coefficients, terms, explicit_terms, dim)

    values = basis.evaluate(initial_conditions)
    duration = float(times[-1] - times[0])
    positions = np.empty((initial_conditions.shape[0], times.size, dim), dtype=float)
    for time_idx, time_value in enumerate(times):
        alpha = 1.0 if duration == 0.0 else float((time_value - times[0]) / duration)
        coefficients = (1.0 - alpha) * identity_coefficients + alpha * final_coefficients
        positions[:, time_idx, :] = values @ coefficients.T

    gradient = final_coefficients @ basis.derivative(1).T
    hessian = (
        np.tensordot(final_coefficients, basis.derivative(2), axes=([1], [2]))
        if order >= 2
        else None
    )
    return positions, {
        "terms": np.asarray(terms, dtype=int),
        "coefficients": final_coefficients,
        "gradient": gradient,
        "hessian": hessian,
    }


def _identity_polynomial_coefficients(
    terms: tuple[tuple[int, ...], ...],
    dim: int,
) -> np.ndarray:
    coefficients = np.zeros((dim, len(terms)), dtype=float)
    for axis in range(dim):
        coefficients[axis, _term_index(terms, _unit_term(dim, axis))] = 1.0
    return coefficients


def _polynomial_translation(map_cfg: Mapping[str, Any], dim: int) -> np.ndarray:
    translation = map_cfg.get("translation")
    if translation is None:
        return np.zeros(dim, dtype=float)
    arr = np.asarray(translation, dtype=float)
    if arr.shape != (dim,):
        raise ValueError("polynomial map translation must have shape (dim,)")
    return arr


def _polynomial_linear_map(map_cfg: Mapping[str, Any], dim: int) -> np.ndarray:
    linear = map_cfg.get("linear", map_cfg.get("linear_map"))
    if linear is not None:
        arr = np.asarray(linear, dtype=float)
        if arr.shape != (dim, dim):
            raise ValueError("polynomial map linear term must have shape (dim, dim)")
        return arr

    matrix = np.eye(dim, dtype=float)
    for axis in range(dim):
        matrix[axis, axis] += 0.02 * ((-1.0) ** axis)
    if dim >= 2:
        matrix[0, 1] = 0.12
        matrix[1, 0] = -0.08
    if dim >= 3:
        matrix[0, 2] = 0.04
        matrix[1, 2] = -0.03
        matrix[2, 0] = 0.05
        matrix[2, 1] = 0.02
    return matrix


def _fill_default_higher_order_coefficients(
    coefficients: np.ndarray,
    terms: tuple[tuple[int, ...], ...],
    scale: float,
) -> None:
    if scale == 0.0:
        return
    for term_idx, powers in enumerate(terms):
        degree = sum(powers)
        if degree < 2:
            continue
        weighted_power_sum = sum((axis + 2) * power for axis, power in enumerate(powers))
        for output_axis in range(coefficients.shape[0]):
            sign = -1.0 if (weighted_power_sum + output_axis + degree) % 2 else 1.0
            magnitude = 1.0 + 0.2 * ((term_idx + 2 * output_axis) % 4)
            coefficients[output_axis, term_idx] = sign * scale * magnitude / degree


def _apply_explicit_polynomial_terms(
    coefficients: np.ndarray,
    terms: tuple[tuple[int, ...], ...],
    explicit_terms: Any,
    dim: int,
) -> None:
    if not isinstance(explicit_terms, list):
        raise ValueError("explicit polynomial terms must be a list")
    for entry in explicit_terms:
        if not isinstance(entry, Mapping):
            raise ValueError("each explicit polynomial term must be a mapping")
        powers = tuple(int(value) for value in entry.get("powers", entry.get("term", ())))
        if len(powers) != dim:
            raise ValueError("explicit polynomial term powers must have length dim")
        output = entry.get("output", entry.get("component", entry.get("axis")))
        coeff = entry.get("coefficient", entry.get("value"))
        if output is None or coeff is None:
            raise ValueError("explicit polynomial terms require output and coefficient")
        output_axis = int(output)
        if output_axis < 0 or output_axis >= dim:
            raise ValueError("explicit polynomial term output is out of bounds")
        coefficients[output_axis, _term_index(terms, powers)] = float(coeff)


def _term_index(terms: tuple[tuple[int, ...], ...], term: tuple[int, ...]) -> int:
    try:
        return terms.index(term)
    except ValueError as exc:
        raise ValueError(f"polynomial term {term!r} is not in the configured basis") from exc


def _unit_term(dim: int, axis: int) -> tuple[int, ...]:
    values = [0] * dim
    values[axis] = 1
    return tuple(values)



def _linear3d_positions(
    initial_conditions: np.ndarray,
    time_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    F_step = np.array([
        [1.05, 0.08, 0.00],
        [-0.03, 0.96, 0.04],
        [0.02, 0.00, 1.02],
    ])
    translation = np.array([0.02, -0.01, 0.015])
    positions = np.empty((initial_conditions.shape[0], time_count, 3), dtype=float)
    positions[:, 0] = initial_conditions
    for i in range(1, time_count):
        positions[:, i] = positions[:, i - 1] @ F_step.T + translation
    return positions, F_step


def _apply_noise_and_dropout(
    positions: np.ndarray,
    observed_mask: np.ndarray,
    cfg: Mapping[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    output = positions.copy()
    mask = observed_mask.copy()
    noise_std = float(cfg.get("noise", {}).get("position_std", 0.0))
    if noise_std > 0:
        output = output + rng.normal(0.0, noise_std, size=output.shape)

    dropout_probability = float(cfg.get("dropout", {}).get("probability", 0.0))
    if dropout_probability > 0:
        drop = rng.random(mask.shape) < dropout_probability
        keep_endpoints = bool(cfg.get("dropout", {}).get("keep_endpoints", True))
        if keep_endpoints:
            drop[:, 0] = False
            drop[:, -1] = False
        mask &= ~drop
        output[~mask] = np.nan
    return output, mask


def _tier_particle_count(tier: Any) -> int:
    return {
        "tiny": 36,
        "small": 400,
        "medium": 2500,
        "large": 10000,
    }.get(str(tier or "tiny"), 36)


def _tier_time_count(tier: Any) -> int:
    return {
        "tiny": 8,
        "small": 50,
        "medium": 100,
        "large": 150,
    }.get(str(tier or "tiny"), 8)
