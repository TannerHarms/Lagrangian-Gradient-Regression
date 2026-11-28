"""Nonlinear regression benchmark figures for Paper 1 experiments."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from lgr.experiments.artifacts import save_json
from lgr.experimental.regression import (
    AnchoredGPDeformationRegression,
    LibraryDeformationRegression,
    LocalLibraryDeformationResult,
    PolynomialBasis,
)
from lgr.regression import PseudoinverseRegression

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lgr-matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


_DIM = 2
_DEFAULT_MAP_ORDER = 5
_DEFAULT_MAX_REGRESSION_ORDER = 5


def _estimator_specs(max_regression_order: int) -> tuple[tuple[str, str], ...]:
    specs = [("regular_lgr", "1st order LGR")]
    specs.extend(
        (f"polynomial_order_{order}", _ordinal_label(order))
        for order in range(2, max_regression_order + 1)
    )
    specs.extend([
        ("anchored_gp", "RBF GP"),
        ("optimized_gp", "Optimized GP"),
    ])
    return tuple(specs)


@dataclass(frozen=True)
class _MapFixture:
    layout: str
    map_index: int
    deformation_family: str
    deformation_name: str
    deformation_label: str
    deformation_metadata: Mapping[str, Any]
    map_order: int
    initial: np.ndarray
    final: np.ndarray
    true_F: np.ndarray
    coefficients: np.ndarray
    terms: tuple[tuple[int, ...], ...]
    analysis_center_index: int | None = None

    @property
    def positions(self) -> np.ndarray:
        return np.stack([self.initial, self.final], axis=1)


@dataclass(frozen=True)
class _EstimatorOutput:
    key: str
    label: str
    predicted: np.ndarray
    F: np.ndarray | None
    local_rms: float
    local_normalized: float
    fit_valid: bool
    center_index: int
    training_indices: np.ndarray
    validation_indices: np.ndarray
    metadata: Mapping[str, Any]
    uncertainty: Mapping[str, float]


@dataclass(frozen=True)
class _AnalyticDeformation:
    name: str
    affine: np.ndarray
    sine_amplitudes: np.ndarray
    sine_wavevectors: np.ndarray
    sine_phases: np.ndarray
    twist_strength: float
    twist_scale: float
    radial_strength: float
    radial_scale: float
    fold_strength: float

    def evaluate(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        x = points[:, 0]
        y = points[:, 1]
        r2 = x**2 + y**2

        linear = points @ self.affine.T

        theta = (
            self.twist_strength * np.exp(-r2 / (self.twist_scale**2))
            + 0.35 * self.twist_strength * r2 / (1.0 + r2)
        )
        c = np.cos(theta)
        s = np.sin(theta)
        twisted = np.column_stack([c * x - s * y, s * x + c * y])
        twist_displacement = twisted - points

        radial_profile = np.tanh(r2 / (self.radial_scale**2))
        radial_displacement = self.radial_strength * radial_profile[:, None] * points

        sine_displacement = np.zeros_like(points)
        for amplitude, wavevector, phase in zip(
            self.sine_amplitudes,
            self.sine_wavevectors,
            self.sine_phases,
        ):
            argument = points @ wavevector + phase
            anchored = np.sin(argument) - math.sin(float(phase))
            sine_displacement += anchored[:, None] * amplitude[None, :]

        fold_displacement = self.fold_strength * np.column_stack([
            (x * y) / (1.0 + r2),
            (x**2 - y**2) / (1.0 + r2),
        ])
        return linear + twist_displacement + radial_displacement + sine_displacement + fold_displacement

    def jacobian(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        x = points[:, 0]
        y = points[:, 1]
        r2 = x**2 + y**2
        n_points = points.shape[0]
        eye = np.eye(_DIM)
        jacobian = np.broadcast_to(self.affine, (n_points, _DIM, _DIM)).copy()

        theta = (
            self.twist_strength * np.exp(-r2 / (self.twist_scale**2))
            + 0.35 * self.twist_strength * r2 / (1.0 + r2)
        )
        dtheta_common = (
            -self.twist_strength
            * np.exp(-r2 / (self.twist_scale**2))
            / (self.twist_scale**2)
            + 0.35 * self.twist_strength / (1.0 + r2) ** 2
        )
        dtheta = 2.0 * points * dtheta_common[:, None]
        c = np.cos(theta)
        s = np.sin(theta)
        rotated = np.stack([
            np.stack([c, -s], axis=1),
            np.stack([s, c], axis=1),
        ], axis=1)
        rotated_derivative = np.stack([
            np.stack([-s, -c], axis=1),
            np.stack([c, -s], axis=1),
        ], axis=1)
        rotated_point_derivative = np.einsum("nij,nj->ni", rotated_derivative, points)
        twist_jacobian = rotated - eye[None, :, :]
        twist_jacobian += np.einsum("ni,nj->nij", rotated_point_derivative, dtheta)
        jacobian += twist_jacobian

        radial_argument = r2 / (self.radial_scale**2)
        radial_profile = np.tanh(radial_argument)
        radial_profile_derivative = (
            (1.0 - radial_profile**2)[:, None]
            * 2.0
            * points
            / (self.radial_scale**2)
        )
        radial_jacobian = self.radial_strength * (
            radial_profile[:, None, None] * eye[None, :, :]
            + np.einsum("ni,nj->nij", points, radial_profile_derivative)
        )
        jacobian += radial_jacobian

        for amplitude, wavevector, phase in zip(
            self.sine_amplitudes,
            self.sine_wavevectors,
            self.sine_phases,
        ):
            argument = points @ wavevector + phase
            jacobian += np.cos(argument)[:, None, None] * np.outer(
                amplitude,
                wavevector,
            )[None, :, :]

        denominator = 1.0 + r2
        denominator_sq = denominator**2
        fold_jacobian = np.empty((n_points, _DIM, _DIM), dtype=float)
        fold_jacobian[:, 0, 0] = y * (denominator - 2.0 * x**2) / denominator_sq
        fold_jacobian[:, 0, 1] = x * (denominator - 2.0 * y**2) / denominator_sq
        fold_jacobian[:, 1, 0] = 2.0 * x * (1.0 + 2.0 * y**2) / denominator_sq
        fold_jacobian[:, 1, 1] = -2.0 * y * (1.0 + 2.0 * x**2) / denominator_sq
        jacobian += self.fold_strength * fold_jacobian
        return jacobian

    def metadata(self) -> dict[str, Any]:
        return {
            "affine": self.affine.tolist(),
            "fold_strength": float(self.fold_strength),
            "radial_scale": float(self.radial_scale),
            "radial_strength": float(self.radial_strength),
            "sine_amplitudes": self.sine_amplitudes.tolist(),
            "sine_phases": self.sine_phases.tolist(),
            "sine_wavevectors": self.sine_wavevectors.tolist(),
            "twist_scale": float(self.twist_scale),
            "twist_strength": float(self.twist_strength),
        }


def run_nonlinear_order_benchmark(
    output_dir: str | Path,
    *,
    map_order: int = _DEFAULT_MAP_ORDER,
    max_regression_order: int = _DEFAULT_MAX_REGRESSION_ORDER,
    optimized_gp_max_degree: int | None = None,
    map_count: int = 5,
    sample_map_count: int = 1,
    grid_size: int = 11,
    circle_count: int = 120,
    radius: float = 0.9,
    circle_std: float | None = None,
    k_neighbors: int | None = None,
    seed: int = 11,
    deformation_family: str = "polynomial",
    deformation_preset: str = "standard",
    nonlinear_scale: float = 0.12,
    gp_kernel_length_scale: float = 2.0,
    gp_regularization: float = 1.0e-8,
    condition_threshold: float = 1.0e14,
) -> dict[str, Any]:
    """Run a nonlinear regression order comparison and save artifacts.

    The benchmark creates multiple deterministic deformation maps, evaluates a
    square grid and a Gaussian point cloud under each map, then compares stable
    first-order LGR, polynomial library regressions, anchored RBF GP regression,
    and a small optimized GP kernel search from one central analysis particle to
    the rest of the tracers.
    """

    if map_order < 2:
        raise ValueError("map_order must be at least 2")
    if max_regression_order < 1:
        raise ValueError("max_regression_order must be at least 1")
    if optimized_gp_max_degree is None:
        optimized_gp_max_degree = map_order
    if optimized_gp_max_degree < 1:
        raise ValueError("optimized_gp_max_degree must be at least 1")
    if deformation_family == "analytic":
        deformation_family = "mixed_analytic"
    if deformation_family not in {"polynomial", "mixed_analytic"}:
        raise ValueError("deformation_family must be 'polynomial' or 'mixed_analytic'")
    if deformation_preset not in {"standard", "dramatic"}:
        raise ValueError("deformation_preset must be 'standard' or 'dramatic'")
    if map_count < 1:
        raise ValueError("map_count must be at least 1")
    if sample_map_count < 0:
        raise ValueError("sample_map_count must be nonnegative")
    if grid_size < 6:
        raise ValueError("grid_size must be at least 6")
    if circle_count < 24:
        raise ValueError("circle_count must be at least 24")
    normal_std = radius / 3.0 if circle_std is None else float(circle_std)
    if normal_std <= 0.0:
        raise ValueError("circle_std must be positive")
    estimators = _estimator_specs(max_regression_order)

    output = Path(output_dir)
    figure_dir = output / "figures"
    data_dir = output / "data"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    cloud_rng = np.random.default_rng(seed + 7919)
    layout_points = {
        "grid": _grid_points(grid_size, radius),
        "circle": _normal_circle_points(circle_count, normal_std, rng=cloud_rng),
    }
    times = np.array([0.0, 1.0], dtype=float)
    stats: list[dict[str, Any]] = []
    sample_figures: dict[str, str] = {}
    for map_index in range(map_count):
        deformation = _make_deformation_map(
            rng,
            deformation_family=deformation_family,
            deformation_preset=deformation_preset,
            map_order=map_order,
            nonlinear_scale=nonlinear_scale,
        )
        for layout, initial in layout_points.items():
            fixture = _MapFixture(
                layout=layout,
                map_index=map_index,
                deformation_family=deformation["family"],
                deformation_name=deformation["name"],
                deformation_label=deformation["label"],
                deformation_metadata=deformation["metadata"],
                map_order=map_order,
                initial=initial,
                final=deformation["evaluate"](initial),
                true_F=deformation["jacobian"](initial),
                coefficients=deformation["coefficients"],
                terms=deformation["terms"],
            )
            np.savez_compressed(
                data_dir / f"{layout}_map{map_index:02d}.npz",
                initial=fixture.initial,
                final=fixture.final,
                true_F=fixture.true_F,
                coefficients=fixture.coefficients,
                terms=np.asarray(fixture.terms, dtype=int).reshape((-1, _DIM)),
                times=times,
                deformation_family=np.asarray(fixture.deformation_family),
                deformation_name=np.asarray(fixture.deformation_name),
                deformation_metadata=np.asarray(json.dumps(fixture.deformation_metadata)),
                map_order=np.asarray(map_order, dtype=int),
            )

            outputs = _fit_all_estimators(
                fixture,
                times,
                max_regression_order=max_regression_order,
                optimized_gp_max_degree=optimized_gp_max_degree,
                gp_kernel_length_scale=gp_kernel_length_scale,
                gp_regularization=gp_regularization,
                condition_threshold=condition_threshold,
            )
            for estimator in outputs:
                stats.append(_statistics_row(fixture, estimator))

            if map_index < sample_map_count:
                figure_path = figure_dir / f"{layout}_map{map_index:02d}_predictions.png"
                _plot_prediction_grid(
                    fixture,
                    outputs,
                    figure_path,
                    title=f"{_layout_title(layout)} sample: {fixture.deformation_label}",
                )
                sample_figures[f"{layout}_map{map_index:02d}"] = str(figure_path)
                if map_index == 0:
                    sample_figures[layout] = str(figure_path)

    stats_csv = output / "stats.csv"
    _write_stats_csv(stats_csv, stats)

    residual_figure = figure_dir / "residual_summary.png"
    _plot_residual_summary(
        stats,
        residual_figure,
        estimators,
        deformation_family=deformation_family,
        map_order=map_order,
    )
    gradient_figure = figure_dir / "gradient_error_summary.png"
    _plot_gradient_error_summary(
        stats,
        gradient_figure,
        estimators,
        deformation_family=deformation_family,
        map_order=map_order,
    )

    summary = {
        "artifact_type": "nonlinear_order_benchmark",
        "order": map_order,
        "map_order": map_order,
        "max_regression_order": max_regression_order,
        "optimized_gp_max_degree": optimized_gp_max_degree,
        "map_count": map_count,
        "sample_map_count": sample_map_count,
        "layouts": ["grid", "circle"],
        "estimators": [
            {"key": key, "label": label} for key, label in estimators
        ],
        "analysis": {
            "analysis_particle_rule": "one central particle per layout/map is used as the only local analysis center; it is chosen as the initial particle closest to the origin",
            "grid_particle_count": int(grid_size * grid_size),
            "circle_particle_count": int(circle_count),
            "circle_sampling": "isotropic normal distribution centered at the origin",
            "circle_standard_deviation": float(normal_std),
            "training_particle_rule": "all displayed non-center particles train the central local model",
            "prediction_error_rule": (
                "the single central local model predicts every non-central tracer; "
                "no predictions are averaged across analysis particles"
            ),
            "sample_figure_rule": (
                "sample figures mark the central analysis tracer with a gold star "
                "and its training particles with black outlines"
            ),
        },
        "config": {
            "map_order": map_order,
            "max_regression_order": max_regression_order,
            "optimized_gp_max_degree": optimized_gp_max_degree,
            "sample_map_count": sample_map_count,
            "deformation_family": deformation_family,
            "deformation_preset": deformation_preset,
            "grid_size": grid_size,
            "circle_count": circle_count,
            "radius": radius,
            "circle_std": float(normal_std),
            "legacy_k_neighbors_ignored": k_neighbors,
            "seed": seed,
            "nonlinear_scale": nonlinear_scale,
            "gp_kernel_length_scale": gp_kernel_length_scale,
            "gp_regularization": gp_regularization,
            "condition_threshold": condition_threshold,
        },
        "statistics": stats,
        "stats_csv": str(stats_csv),
        "figures": {
            **sample_figures,
            "residual_summary": str(residual_figure),
            "gradient_error_summary": str(gradient_figure),
        },
    }
    summary_json = save_json(output / "summary.json", summary)
    summary["summary_json"] = str(summary_json)
    _write_summary_markdown(output / "summary.md", summary)
    return summary


def _make_deformation_map(
    rng: np.random.Generator,
    *,
    deformation_family: str,
    deformation_preset: str,
    map_order: int,
    nonlinear_scale: float,
) -> dict[str, Any]:
    preset_label = f"{deformation_preset} " if deformation_preset != "standard" else ""
    if deformation_family == "polynomial":
        coefficients, terms = _make_polynomial_coefficients(
            rng,
            map_order=map_order,
            deformation_preset=deformation_preset,
            nonlinear_scale=nonlinear_scale,
        )
        return {
            "family": "polynomial",
            "name": f"polynomial_order_{map_order}",
            "label": f"{preset_label}{_ordinal_label(map_order).lower()} deformation",
            "metadata": {
                "coefficient_shape": list(coefficients.shape),
                "term_count": len(terms),
            },
            "coefficients": coefficients,
            "terms": terms,
            "evaluate": lambda points: _evaluate_polynomial(
                points,
                coefficients,
                terms,
                map_order,
            ),
            "jacobian": lambda points: _evaluate_polynomial_jacobian(
                points,
                coefficients,
                terms,
            ),
        }
    if deformation_family == "mixed_analytic":
        analytic = _make_mixed_analytic_deformation(
            rng,
            deformation_preset=deformation_preset,
            nonlinear_scale=nonlinear_scale,
        )
        return {
            "family": "mixed_analytic",
            "name": analytic.name,
            "label": f"{preset_label}mixed analytic deformation",
            "metadata": analytic.metadata(),
            "coefficients": np.empty((_DIM, 0), dtype=float),
            "terms": tuple(),
            "evaluate": analytic.evaluate,
            "jacobian": analytic.jacobian,
        }
    raise ValueError(f"unsupported deformation family: {deformation_family!r}")


def _make_mixed_analytic_deformation(
    rng: np.random.Generator,
    *,
    deformation_preset: str,
    nonlinear_scale: float,
) -> _AnalyticDeformation:
    preset = _deformation_preset_config(deformation_preset)
    angle = rng.uniform(*preset["angle"])
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    stretch = np.diag([
        rng.uniform(*preset["stretch_x"]),
        rng.uniform(*preset["stretch_y"]),
    ])
    shear = np.array([
        [1.0, rng.uniform(*preset["shear_xy"])],
        [rng.uniform(*preset["shear_yx"]), 1.0],
    ])
    affine = rotation @ shear @ stretch

    scale = nonlinear_scale * preset["top_order_multiplier"]
    term_count = 4
    directions = rng.uniform(-1.0, 1.0, size=(term_count, _DIM))
    direction_norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / np.maximum(direction_norms, np.finfo(float).eps)
    frequencies = rng.uniform(2.0, 5.0, size=(term_count, 1))
    sine_wavevectors = directions * frequencies
    sine_amplitudes = rng.normal(0.0, 0.16 * scale, size=(term_count, _DIM))
    sine_phases = rng.uniform(-math.pi, math.pi, size=term_count)

    preset_multiplier = preset["nonlinear_multiplier"]
    return _AnalyticDeformation(
        name="mixed_analytic_twist_sine_radial",
        affine=affine,
        sine_amplitudes=sine_amplitudes,
        sine_wavevectors=sine_wavevectors,
        sine_phases=sine_phases,
        twist_strength=float(rng.uniform(0.45, 0.85) * scale * preset_multiplier),
        twist_scale=float(rng.uniform(0.55, 1.05)),
        radial_strength=float(rng.uniform(0.12, 0.28) * scale * preset_multiplier),
        radial_scale=float(rng.uniform(0.55, 1.15)),
        fold_strength=float(rng.uniform(0.10, 0.24) * scale * preset_multiplier),
    )


def _make_polynomial_coefficients(
    rng: np.random.Generator,
    *,
    map_order: int,
    deformation_preset: str,
    nonlinear_scale: float,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    basis = PolynomialBasis(order=map_order, dim=_DIM, include_intercept=True)
    terms = basis.terms
    coefficients = np.zeros((_DIM, len(terms)), dtype=float)
    preset = _deformation_preset_config(deformation_preset)

    angle = rng.uniform(*preset["angle"])
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    stretch = np.diag([
        rng.uniform(*preset["stretch_x"]),
        rng.uniform(*preset["stretch_y"]),
    ])
    shear = np.array([
        [1.0, rng.uniform(*preset["shear_xy"])],
        [rng.uniform(*preset["shear_yx"]), 1.0],
    ])
    linear = rotation @ shear @ stretch

    for axis in range(_DIM):
        coefficients[:, _term_index(terms, _unit_term(axis))] = linear[:, axis]

    for term_idx, powers in enumerate(terms):
        degree = sum(powers)
        if degree < 2:
            continue
        degree_scale = (
            nonlinear_scale
            * preset["nonlinear_multiplier"]
            * (1.1 if degree == map_order else 0.85)
            / degree
        )
        coefficients[:, term_idx] = rng.normal(0.0, degree_scale, size=_DIM)

    # Ensure the benchmark has irreducible top-order content in both outputs.
    for powers, values in _forced_top_order_terms(map_order).items():
        coefficients[:, _term_index(terms, powers)] += (
            nonlinear_scale
            * preset["top_order_multiplier"]
            * np.asarray(values)
        )

    return coefficients, terms


def _deformation_preset_config(name: str) -> dict[str, Any]:
    if name == "standard":
        return {
            "angle": (-0.35, 0.35),
            "stretch_x": (0.92, 1.16),
            "stretch_y": (0.86, 1.08),
            "shear_xy": (0.18, 0.38),
            "shear_yx": (-0.32, -0.12),
            "nonlinear_multiplier": 1.0,
            "top_order_multiplier": 1.0,
        }
    if name == "dramatic":
        return {
            "angle": (-0.75, 0.75),
            "stretch_x": (1.55, 2.25),
            "stretch_y": (0.42, 0.78),
            "shear_xy": (0.65, 1.20),
            "shear_yx": (-0.90, -0.35),
            "nonlinear_multiplier": 1.35,
            "top_order_multiplier": 2.0,
        }
    raise ValueError("unknown deformation preset")


def _forced_top_order_terms(map_order: int) -> dict[tuple[int, int], tuple[float, float]]:
    terms: dict[tuple[int, int], tuple[float, float]] = {
        (map_order, 0): (0.85, -0.30),
        (max(map_order - 1, 0), 1): (-0.45, 0.60),
        (1, max(map_order - 1, 0)): (0.35, -0.70),
        (0, map_order): (-0.55, 0.40),
    }
    if map_order >= 4:
        x_power = map_order // 2
        terms[(x_power, map_order - x_power)] = (0.25, -0.35)
    return terms


def _grid_points(grid_size: int, radius: float) -> np.ndarray:
    values = np.linspace(-radius, radius, grid_size)
    grid_x, grid_y = np.meshgrid(values, values, indexing="xy")
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def _normal_circle_points(
    count: int,
    std: float,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    return rng.normal(0.0, std, size=(count, _DIM))


def _evaluate_polynomial(
    points: np.ndarray,
    coefficients: np.ndarray,
    terms: tuple[tuple[int, ...], ...],
    map_order: int,
) -> np.ndarray:
    basis = PolynomialBasis(order=map_order, dim=_DIM, include_intercept=True)
    if basis.terms != terms:
        raise ValueError("unexpected polynomial basis term ordering")
    return basis.evaluate(points) @ coefficients.T


def _evaluate_polynomial_jacobian(
    points: np.ndarray,
    coefficients: np.ndarray,
    terms: tuple[tuple[int, ...], ...],
) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    jacobian = np.zeros((points.shape[0], _DIM, _DIM), dtype=float)
    for term_idx, powers in enumerate(terms):
        powers_arr = np.asarray(powers, dtype=int)
        for axis in range(_DIM):
            if powers_arr[axis] == 0:
                continue
            derivative_powers = powers_arr.copy()
            derivative_powers[axis] -= 1
            derivative_values = powers_arr[axis] * np.prod(
                points ** derivative_powers[None, :],
                axis=1,
            )
            jacobian[:, :, axis] += derivative_values[:, None] * coefficients[:, term_idx][None, :]
    return jacobian


def _fit_all_estimators(
    fixture: _MapFixture,
    times: np.ndarray,
    *,
    max_regression_order: int,
    optimized_gp_max_degree: int,
    gp_kernel_length_scale: float,
    gp_regularization: float,
    condition_threshold: float,
) -> list[_EstimatorOutput]:
    del times

    positions = fixture.positions
    pos0 = positions[:, 0, :]
    pos1 = positions[:, 1, :]
    if fixture.analysis_center_index is None:
        center_index = _central_particle_index(pos0)
    else:
        center_index = int(fixture.analysis_center_index)
        if center_index < 0 or center_index >= pos0.shape[0]:
            raise ValueError("fixture analysis_center_index is out of bounds")
    training_indices = _all_noncenter_indices(pos0, center_index)
    validation_indices = _validation_neighbor_indices(training_indices)
    center0 = pos0[center_index]
    center1 = pos1[center_index]
    X0 = (pos0[training_indices] - center0).T
    X1 = (pos1[training_indices] - center1).T
    outputs: list[_EstimatorOutput] = []

    start = time.perf_counter()
    linear = _fit_central_linear(pos0, pos1, center_index, training_indices)
    elapsed = time.perf_counter() - start
    outputs.append(
        _EstimatorOutput(
            key="regular_lgr",
            label="1st order LGR",
            predicted=linear["predicted"],
            F=linear["F"],
            local_rms=linear["local_rms"],
            local_normalized=linear["local_normalized"],
            fit_valid=linear["valid"],
            center_index=center_index,
            training_indices=training_indices,
            validation_indices=validation_indices,
            metadata={"fit_seconds": float(elapsed)},
            uncertainty={},
        )
    )

    for order in range(2, max_regression_order + 1):
        start = time.perf_counter()
        regression = LibraryDeformationRegression(
            PolynomialBasis(order=order, dim=_DIM),
            regularization=0.0,
            length_scale="rms",
            condition_threshold=condition_threshold,
        )
        local = regression(X0, X1)
        local_F = _finite_matrix_or_none(local.F)
        predicted = _predict_local_library_positions(
            pos0,
            center0,
            center1,
            local,
        )
        elapsed = time.perf_counter() - start
        outputs.append(
            _EstimatorOutput(
                key=f"polynomial_order_{order}",
                label=_ordinal_label(order),
                predicted=predicted,
                F=local_F,
                local_rms=float(local.rms_residual) if local.rms_residual is not None else float("nan"),
                local_normalized=(
                    float(local.normalized_residual)
                    if local.normalized_residual is not None
                    else float("nan")
                ),
                fit_valid=local.valid,
                center_index=center_index,
                training_indices=training_indices,
                validation_indices=validation_indices,
                metadata={"fit_seconds": float(elapsed)},
                uncertainty={},
            )
        )

    start = time.perf_counter()
    gp_local = AnchoredGPDeformationRegression(
        kernel_length_scale=gp_kernel_length_scale,
        regularization=gp_regularization,
        signal_variance=1.0,
        length_scale="rms",
        condition_threshold=condition_threshold,
        prior_mean="linear",
        compute_hessian=True,
    )(X0, X1)
    gp_predicted = _predict_local_gp_positions(
        pos0,
        center0,
        center1,
        X0.T,
        gp_local,
        kernel={"type": "rbf", "length_scale": gp_kernel_length_scale},
    )
    elapsed = time.perf_counter() - start
    outputs.append(
        _EstimatorOutput(
            key="anchored_gp",
            label="RBF GP",
            predicted=gp_predicted,
            F=_finite_matrix_or_none(gp_local.F),
            local_rms=float(gp_local.rms_residual) if gp_local.rms_residual is not None else float("nan"),
            local_normalized=(
                float(gp_local.normalized_residual)
                if gp_local.normalized_residual is not None
                else float("nan")
            ),
            fit_valid=gp_local.valid,
            center_index=center_index,
            training_indices=training_indices,
            validation_indices=validation_indices,
            metadata={
                "fit_seconds": float(elapsed),
                "kernel": "rbf",
                "kernel_length_scale": gp_kernel_length_scale,
            },
            uncertainty={
                "prediction_uncertainty_mean": _nanmean_sqrt(gp_local.prediction_variance),
                "F_uncertainty_mean": _nanmean_sqrt_sum(gp_local.F_variance),
                "hessian_uncertainty_mean": _nanmean_sqrt_sum(gp_local.hessian_variance),
            },
        )
    )

    start = time.perf_counter()
    optimized = _fit_optimized_gp_positions(
        pos0,
        pos1,
        center_index,
        training_indices,
        validation_indices,
        optimized_gp_max_degree=optimized_gp_max_degree,
        condition_threshold=condition_threshold,
    )
    elapsed = time.perf_counter() - start
    outputs.append(
        _EstimatorOutput(
            key="optimized_gp",
            label="Optimized GP",
            predicted=optimized["predicted"],
            F=optimized["F"],
            local_rms=optimized["local_rms"],
            local_normalized=optimized["local_normalized"],
            fit_valid=optimized["valid"],
            center_index=center_index,
            training_indices=training_indices,
            validation_indices=validation_indices,
            metadata={**optimized["metadata"], "fit_seconds": float(elapsed)},
            uncertainty={},
        )
    )
    return outputs


def _central_particle_index(points: np.ndarray) -> int:
    return int(np.argmin(np.linalg.norm(points, axis=1)))


def _all_noncenter_indices(
    points: np.ndarray,
    center_index: int,
) -> np.ndarray:
    delta = points - points[center_index]
    distance = np.linalg.norm(delta, axis=1)
    order = np.argsort(distance, kind="mergesort")
    return order[order != center_index]


def _validation_neighbor_indices(training_indices: np.ndarray) -> np.ndarray:
    if training_indices.size < 8:
        return training_indices[:0]
    count = max(4, training_indices.size // 4)
    positions = np.unique(
        np.linspace(0, training_indices.size - 1, count, dtype=int)
    )
    return training_indices[positions]


def _fit_central_linear(
    pos0: np.ndarray,
    pos1: np.ndarray,
    center_index: int,
    training_indices: np.ndarray,
) -> dict[str, Any]:
    center0 = pos0[center_index]
    center1 = pos1[center_index]
    X0 = (pos0[training_indices] - center0).T
    X1 = (pos1[training_indices] - center1).T
    predicted = np.full_like(pos1, np.nan)
    if training_indices.size < _DIM or np.linalg.matrix_rank(X0) < _DIM:
        return _invalid_fit(predicted)

    F = PseudoinverseRegression()(X0, X1)
    rel_pred = (pos0 - center0) @ F.T
    predicted = center1 + rel_pred
    train_pred = rel_pred[training_indices]
    rms, normalized = _relative_residual_stats(
        train_pred,
        pos1[training_indices] - center1,
    )
    return {
        "valid": bool(np.all(np.isfinite(predicted))),
        "predicted": predicted,
        "F": _finite_matrix_or_none(F),
        "local_rms": rms,
        "local_normalized": normalized,
    }


def _predict_local_library_positions(
    pos0: np.ndarray,
    center0: np.ndarray,
    center1: np.ndarray,
    local: LocalLibraryDeformationResult,
) -> np.ndarray:
    predicted = np.full_like(pos0, np.nan)
    if not local.valid or local.F is None:
        return predicted
    h = float(local.length_scale)
    if not np.isfinite(h) or h <= np.finfo(float).eps:
        return predicted
    xi = (pos0 - center0) / h
    rel_pred = _predict_polynomial_relative(xi, local.coefficients, local.basis_terms)
    predicted = center1 + rel_pred
    return predicted


def _predict_local_gp_positions(
    pos0: np.ndarray,
    center0: np.ndarray,
    center1: np.ndarray,
    train_rel0: np.ndarray,
    local: LocalLibraryDeformationResult,
    *,
    kernel: Mapping[str, Any],
) -> np.ndarray:
    predicted = np.full_like(pos0, np.nan)
    if not local.valid:
        return predicted
    h = float(local.length_scale)
    if not np.isfinite(h) or h <= np.finfo(float).eps:
        return predicted
    xi = (pos0 - center0) / h
    centers = train_rel0 / h
    K = _anchored_kernel(xi, centers, kernel=kernel)
    rel_pred = K @ local.coefficients.T
    return center1 + rel_pred


def _invalid_fit(predicted: np.ndarray) -> dict[str, Any]:
    return {
        "valid": False,
        "predicted": predicted,
        "F": None,
        "local_rms": float("nan"),
        "local_normalized": float("nan"),
    }


def _finite_matrix_or_none(values: np.ndarray | None) -> np.ndarray | None:
    """Return ``values`` if it is a finite square matrix, else ``None``.

    Squareness rather than ``(_DIM, _DIM)``: the derivative-extraction path is
    dimension-general, and pinning the check to 2D turned a valid 3D gradient
    into a silent ``None``. The rest of this module is still 2D by
    construction; this just stops the guard from being the reason why.
    """

    if values is None:
        return None
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or not np.all(np.isfinite(arr)):
        return None
    return arr


def _relative_residual_stats(
    predicted_relative: np.ndarray,
    observed_relative: np.ndarray,
) -> tuple[float, float]:
    residual = observed_relative - predicted_relative
    finite = np.all(np.isfinite(residual), axis=1)
    if not np.any(finite):
        return float("nan"), float("nan")
    residual = residual[finite]
    observed = observed_relative[finite]
    norms = np.linalg.norm(residual, axis=1)
    rms = float(np.sqrt(np.mean(norms**2)))
    scale = float(np.sqrt(np.mean(np.sum(observed**2, axis=1))))
    return rms, rms / (scale + np.finfo(float).eps)


def _predict_polynomial_relative(
    xi: np.ndarray,
    coefficients: np.ndarray,
    terms: tuple[tuple[int, ...], ...],
) -> np.ndarray:
    columns = [
        np.prod(xi ** np.asarray(term, dtype=int)[None, :], axis=1)
        for term in terms
    ]
    design = np.column_stack(columns)
    return design @ coefficients[:, : len(terms)].T


def _fit_optimized_gp_positions(
    pos0: np.ndarray,
    pos1: np.ndarray,
    center_index: int,
    training_indices: np.ndarray,
    validation_indices: np.ndarray,
    *,
    optimized_gp_max_degree: int,
    condition_threshold: float,
) -> dict[str, Any]:
    center0 = pos0[center_index]
    center1 = pos1[center_index]
    use_validation = validation_indices.size > 0
    fit_indices = training_indices[
        ~np.isin(training_indices, validation_indices)
    ] if use_validation else training_indices
    if fit_indices.size < _DIM:
        fit_indices = training_indices
        validation_indices = training_indices
        use_validation = True

    best_score = math.inf
    best_kernel: dict[str, Any] | None = None
    best_model: dict[str, Any] | None = None
    train_rel0 = pos0[fit_indices] - center0
    train_rel1 = pos1[fit_indices] - center1
    valid_rel0 = pos0[validation_indices] - center0
    valid_rel1 = pos1[validation_indices] - center1

    for candidate in _gp_kernel_candidates(optimized_gp_max_degree):
        model = _fit_gp_kernel_model(
            train_rel0,
            train_rel1,
            candidate,
            condition_threshold=condition_threshold,
        )
        if not model["valid"]:
            continue
        if use_validation and validation_indices.size > 0:
            valid_pred = _predict_gp_relative_model(valid_rel0, model)
            score, _ = _relative_residual_stats(valid_pred, valid_rel1)
        else:
            train_pred = _predict_gp_relative_model(train_rel0, model)
            score, _ = _relative_residual_stats(train_pred, train_rel1)
        if np.isfinite(score) and score < best_score:
            best_score = float(score)
            best_kernel = dict(candidate)
            best_model = model

    predicted = np.full_like(pos1, np.nan)
    if best_kernel is None or best_model is None:
        return {
            **_invalid_fit(predicted),
            "metadata": {
                "optimized_kernel": None,
                "optimized_validation_rms": float("nan"),
            },
        }

    final_model = _fit_gp_kernel_model(
        pos0[training_indices] - center0,
        pos1[training_indices] - center1,
        best_kernel,
        condition_threshold=condition_threshold,
    )
    if not final_model["valid"]:
        final_model = best_model
        final_training_indices = fit_indices
    else:
        final_training_indices = training_indices

    rel_pred = _predict_gp_relative_model(pos0 - center0, final_model)
    predicted = center1 + rel_pred
    F = _gp_model_gradient(final_model)
    train_pred = _predict_gp_relative_model(
        pos0[final_training_indices] - center0,
        final_model,
    )
    rms, normalized = _relative_residual_stats(
        train_pred,
        pos1[final_training_indices] - center1,
    )
    metadata = {
        "optimized_kernel": _kernel_label(best_kernel),
        "optimized_kernel_type": best_kernel["type"],
        "optimized_regularization": float(best_kernel["regularization"]),
        "optimized_validation_rms": best_score,
        "optimized_validation_count": int(validation_indices.size),
        "optimized_fit_count": int(fit_indices.size),
        "optimized_condition_number": float(final_model["condition_number"]),
    }
    for key in ("length_scale", "alpha", "degree"):
        if key in best_kernel:
            metadata[f"optimized_{key}"] = best_kernel[key]
    return {
        "valid": bool(np.all(np.isfinite(predicted))),
        "predicted": predicted,
        "F": F,
        "local_rms": rms,
        "local_normalized": normalized,
        "metadata": metadata,
    }


def _fit_gp_kernel_model(
    train_rel0: np.ndarray,
    train_rel1: np.ndarray,
    kernel: Mapping[str, Any],
    *,
    condition_threshold: float,
) -> dict[str, Any]:
    h = _rms_length_scale(train_rel0)
    if train_rel0.shape[0] < _DIM or not np.isfinite(h) or h <= np.finfo(float).eps:
        return {"valid": False}
    centers = train_rel0 / h
    K = _anchored_kernel(centers, centers, kernel=kernel)
    if not np.all(np.isfinite(K)):
        return {"valid": False}
    reg = float(kernel.get("regularization", 1.0e-8))
    K_reg = K + reg * np.eye(K.shape[0])
    rank = int(np.linalg.matrix_rank(K_reg))
    condition = float(np.linalg.cond(K_reg)) if rank == K_reg.shape[0] else math.inf
    if not np.isfinite(condition) or condition > condition_threshold:
        return {"valid": False, "condition_number": condition}
    try:
        alpha = np.linalg.solve(K_reg, train_rel1)
    except np.linalg.LinAlgError:
        return {"valid": False, "condition_number": condition}
    if not np.all(np.isfinite(alpha)):
        return {"valid": False, "condition_number": condition}
    return {
        "valid": True,
        "h": float(h),
        "centers": centers,
        "alpha": alpha,
        "kernel": dict(kernel),
        "condition_number": condition,
    }


def _predict_gp_relative_model(rel0: np.ndarray, model: Mapping[str, Any]) -> np.ndarray:
    if not model.get("valid", False):
        return np.full((rel0.shape[0], _DIM), np.nan)
    xi = rel0 / float(model["h"])
    K = _anchored_kernel(xi, model["centers"], kernel=model["kernel"])
    return K @ model["alpha"]


def _gp_model_gradient(model: Mapping[str, Any]) -> np.ndarray | None:
    """Deformation gradient of a fitted optimized-GP model, analytically.

    ``F[m, a] = (1/h) * sum_j alpha[j, m] * dkappa0/dxi_a(0, xi_j)``.

    This used to central-difference :func:`_predict_gp_relative_model`, which
    contradicted the framework's own principle that derivative extraction "is
    not a numerical differentiation step and does not introduce an additional
    noisy operation" -- and made this row methodologically inconsistent with
    ``anchored_gp``, which has always used the analytic kernel derivative. The
    closed forms below cover every candidate family, so the two GP rows are
    now the same kind of estimator. It is also dimension-general, where the
    finite-difference version was hard-coded to 2D.
    """

    if not model.get("valid", False):
        return None
    h = float(model["h"])
    if not np.isfinite(h) or h <= np.finfo(float).eps:
        return None
    d1 = _anchored_kernel_d1_at_zero(model["centers"], kernel=model["kernel"])
    if d1 is None:
        return None
    # alpha is (n_centers, dim); d1 is (n_centers, dim).
    F = (np.asarray(model["alpha"], dtype=float).T @ d1) / h
    return _finite_matrix_or_none(F)


def _anchored_kernel_d1_at_zero(
    centers: np.ndarray,
    *,
    kernel: Mapping[str, Any],
) -> np.ndarray | None:
    """``dkappa0/dxi_a(0, c)`` for every centre, shape ``(n_centers, dim)``.

    For a stationary kernel ``sv * g(r)`` the gradient at the origin toward a
    centre ``c`` is ``-sv * g'(|c|) * c / |c|``; the anchoring subtraction
    contributes nothing because ``g'(0) = 0`` for every smooth family here.
    The polynomial kernel is not stationary and is differentiated directly:
    ``kappa = sv (1 + xi.c / l^2)^p`` gives ``sv * p * c_a / l^2`` at the
    origin, and its anchoring term ``kappa(xi, 0) = sv`` is constant.
    """

    c = np.asarray(centers, dtype=float)
    kernel_type = str(kernel.get("type", "rbf"))
    signal_variance = float(kernel.get("signal_variance", 1.0))
    length_scale = float(kernel.get("length_scale", 1.0))
    if length_scale <= 0.0:
        raise ValueError("kernel length_scale must be positive")

    if kernel_type == "polynomial":
        degree = int(kernel.get("degree", 2))
        return signal_variance * degree * c / (length_scale**2)

    norm = np.linalg.norm(c, axis=1)
    if kernel_type == "rbf":
        radial = (
            signal_variance
            * np.exp(-(norm**2) / (2.0 * length_scale**2))
            / length_scale**2
        )
    elif kernel_type == "matern32":
        a = math.sqrt(3.0) / length_scale
        radial = signal_variance * a**2 * np.exp(-a * norm)
    elif kernel_type == "matern52":
        a = math.sqrt(5.0) / length_scale
        radial = signal_variance * (a**2 / 3.0) * (1.0 + a * norm) * np.exp(-a * norm)
    elif kernel_type == "rational_quadratic":
        alpha = float(kernel.get("alpha", 1.0))
        radial = (
            signal_variance
            * (1.0 + norm**2 / (2.0 * alpha * length_scale**2)) ** (-alpha - 1.0)
            / length_scale**2
        )
    else:
        raise ValueError(f"unsupported optimized GP kernel: {kernel_type!r}")
    return c * radial[:, None]


def _rms_length_scale(points: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(points**2, axis=1))))


def _gp_kernel_candidates(max_polynomial_degree: int) -> list[dict[str, Any]]:
    regs = (1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4)
    length_scales = (0.35, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0)
    candidates: list[dict[str, Any]] = []
    for kernel_type in ("rbf", "matern32", "matern52"):
        for length_scale in length_scales:
            for reg in regs:
                candidates.append({
                    "type": kernel_type,
                    "length_scale": length_scale,
                    "regularization": reg,
                })
    for length_scale in length_scales:
        for alpha in (0.5, 2.0):
            for reg in regs:
                candidates.append({
                    "type": "rational_quadratic",
                    "length_scale": length_scale,
                    "alpha": alpha,
                    "regularization": reg,
                })
    for degree in range(2, max_polynomial_degree + 1):
        for length_scale in (0.75, 1.0, 1.5):
            for reg in regs:
                candidates.append({
                    "type": "polynomial",
                    "degree": degree,
                    "length_scale": length_scale,
                    "regularization": reg,
                })
    return candidates


def _anchored_kernel(
    x: np.ndarray,
    y: np.ndarray,
    *,
    kernel: Mapping[str, Any],
) -> np.ndarray:
    zero_x = np.zeros((1, x.shape[1]), dtype=float)
    zero_y = np.zeros((1, y.shape[1]), dtype=float)
    return (
        _kernel_base(x, y, kernel=kernel)
        - _kernel_base(x, zero_x, kernel=kernel)
        - _kernel_base(zero_y, y, kernel=kernel)
        + _kernel_base(zero_x, zero_y, kernel=kernel)[0, 0]
    )


def _kernel_base(
    x: np.ndarray,
    y: np.ndarray,
    *,
    kernel: Mapping[str, Any],
) -> np.ndarray:
    kernel_type = str(kernel.get("type", "rbf"))
    signal_variance = float(kernel.get("signal_variance", 1.0))
    length_scale = float(kernel.get("length_scale", 1.0))
    if length_scale <= 0.0:
        raise ValueError("kernel length_scale must be positive")

    if kernel_type == "polynomial":
        degree = int(kernel.get("degree", 2))
        dot = (x @ y.T) / (length_scale**2)
        return signal_variance * (1.0 + dot) ** degree

    sq_dist = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2)
    r = np.sqrt(np.maximum(sq_dist, 0.0))
    if kernel_type == "rbf":
        return signal_variance * np.exp(-sq_dist / (2.0 * length_scale**2))
    if kernel_type == "matern32":
        scaled = math.sqrt(3.0) * r / length_scale
        return signal_variance * (1.0 + scaled) * np.exp(-scaled)
    if kernel_type == "matern52":
        scaled = math.sqrt(5.0) * r / length_scale
        return signal_variance * (
            1.0 + scaled + scaled**2 / 3.0
        ) * np.exp(-scaled)
    if kernel_type == "rational_quadratic":
        alpha = float(kernel.get("alpha", 1.0))
        return signal_variance * (
            1.0 + sq_dist / (2.0 * alpha * length_scale**2)
        ) ** (-alpha)
    raise ValueError(f"unsupported optimized GP kernel: {kernel_type!r}")


def _kernel_label(kernel: Mapping[str, Any]) -> str:
    kernel_type = str(kernel.get("type"))
    if kernel_type == "polynomial":
        return (
            f"polynomial_d{int(kernel['degree'])}"
            f"_l{float(kernel['length_scale']):g}"
            f"_reg{float(kernel['regularization']):g}"
        )
    if kernel_type == "rational_quadratic":
        return (
            f"rq_l{float(kernel['length_scale']):g}"
            f"_a{float(kernel['alpha']):g}"
            f"_reg{float(kernel['regularization']):g}"
        )
    return (
        f"{kernel_type}_l{float(kernel['length_scale']):g}"
        f"_reg{float(kernel['regularization']):g}"
    )


def _statistics_row(
    fixture: _MapFixture,
    estimator: _EstimatorOutput,
) -> dict[str, Any]:
    error = np.linalg.norm(estimator.predicted - fixture.final, axis=1)
    target_mask = np.ones(error.shape, dtype=bool)
    target_mask[estimator.center_index] = False
    finite = target_mask & np.isfinite(error)
    center_final = fixture.final[estimator.center_index]
    target_relative = fixture.final[target_mask] - center_final
    endpoint_scale = float(np.sqrt(np.mean(np.sum(target_relative**2, axis=1)))) if target_relative.size else float("nan")
    endpoint_rmse = _rms(error[finite])
    endpoint_mae = _nanmean(error[finite])
    endpoint_median = _nanmedian(error[finite])
    endpoint_p95 = _nanpercentile(error[finite], 95.0)
    endpoint_max = _nanmax(error[finite])
    true_F = fixture.true_F[estimator.center_index]
    gradient_stats = _gradient_error_stats(estimator.F, true_F)
    row = {
        "layout": fixture.layout,
        "map_index": fixture.map_index,
        "map_order": int(fixture.map_order),
        "deformation_family": fixture.deformation_family,
        "deformation_name": fixture.deformation_name,
        "estimator": estimator.key,
        "label": estimator.label,
        "particle_count": int(fixture.initial.shape[0]),
        "target_particle_count": int(np.sum(target_mask)),
        "center_index": int(estimator.center_index),
        "center_initial_x": float(fixture.initial[estimator.center_index, 0]),
        "center_initial_y": float(fixture.initial[estimator.center_index, 1]),
        "training_neighbor_count": int(estimator.training_indices.size),
        "validation_neighbor_count": int(estimator.validation_indices.size),
        "attempted_analysis_particle_count": 1,
        "analysis_particle_count": int(bool(estimator.fit_valid)),
        "prediction_valid_fraction": _fraction_true(finite[target_mask]),
        "fit_valid_fraction": float(bool(estimator.fit_valid)),
        "prediction_error_scope": "in_sample_training_endpoints",
        "endpoint_fit_rmse": endpoint_rmse,
        "endpoint_fit_mae": endpoint_mae,
        "endpoint_fit_median": endpoint_median,
        "endpoint_fit_p95": endpoint_p95,
        "endpoint_fit_max": endpoint_max,
        "endpoint_fit_scale": endpoint_scale,
        "endpoint_fit_normalized_rmse": endpoint_rmse / (endpoint_scale + np.finfo(float).eps),
        "prediction_rmse": endpoint_rmse,
        "prediction_mae": endpoint_mae,
        "prediction_median": endpoint_median,
        "prediction_p95": endpoint_p95,
        "prediction_max": endpoint_max,
        "local_rms_mean": float(estimator.local_rms),
        "local_normalized_mean": float(estimator.local_normalized),
    }
    row.update(gradient_stats)
    time_horizon = fixture.deformation_metadata.get("time_horizon")
    if time_horizon is not None:
        row.update(_ftle_error_stats(estimator.F, true_F, float(time_horizon)))
    row.update(estimator.metadata)
    row.update(estimator.uncertainty)
    return row


def _gradient_error_stats(
    estimated_F: np.ndarray | None,
    true_F: np.ndarray,
) -> dict[str, float]:
    true_norm = float(np.linalg.norm(true_F, ord="fro"))
    true_det = float(np.linalg.det(true_F))
    if estimated_F is None or not np.all(np.isfinite(estimated_F)):
        return {
            "F_valid": 0.0,
            "F_error_fro": float("nan"),
            "F_error_rmse": float("nan"),
            "F_relative_error": float("nan"),
            "F_max_abs_error": float("nan"),
            "F_estimate_fro": float("nan"),
            "F_true_fro": true_norm,
            "F_det_error": float("nan"),
            "F_true_det": true_det,
            "F_estimate_det": float("nan"),
        }
    error = estimated_F - true_F
    estimate_det = float(np.linalg.det(estimated_F))
    error_fro = float(np.linalg.norm(error, ord="fro"))
    return {
        "F_valid": 1.0,
        "F_error_fro": error_fro,
        "F_error_rmse": error_fro / math.sqrt(float(true_F.size)),
        "F_relative_error": error_fro / (true_norm + np.finfo(float).eps),
        "F_max_abs_error": float(np.max(np.abs(error))),
        "F_estimate_fro": float(np.linalg.norm(estimated_F, ord="fro")),
        "F_true_fro": true_norm,
        "F_det_error": abs(estimate_det - true_det),
        "F_true_det": true_det,
        "F_estimate_det": estimate_det,
    }


def _ftle_error_stats(
    estimated_F: np.ndarray | None,
    true_F: np.ndarray,
    time_horizon: float,
) -> dict[str, float]:
    true_ftle = _ftle_from_F(true_F, time_horizon)
    if estimated_F is None or not np.all(np.isfinite(estimated_F)):
        return {
            "ftle_valid": 0.0,
            "ftle_true": true_ftle,
            "ftle_estimate": float("nan"),
            "ftle_error_signed": float("nan"),
            "ftle_error_abs": float("nan"),
            "ftle_relative_error": float("nan"),
        }
    estimate_ftle = _ftle_from_F(estimated_F, time_horizon)
    if not np.isfinite(true_ftle) or not np.isfinite(estimate_ftle):
        return {
            "ftle_valid": 0.0,
            "ftle_true": true_ftle,
            "ftle_estimate": estimate_ftle,
            "ftle_error_signed": float("nan"),
            "ftle_error_abs": float("nan"),
            "ftle_relative_error": float("nan"),
        }
    signed_error = estimate_ftle - true_ftle
    error = abs(signed_error)
    return {
        "ftle_valid": 1.0,
        "ftle_true": true_ftle,
        "ftle_estimate": estimate_ftle,
        "ftle_error_signed": signed_error,
        "ftle_error_abs": error,
        "ftle_relative_error": error / (abs(true_ftle) + np.finfo(float).eps),
    }


def _ftle_from_F(F: np.ndarray, time_horizon: float) -> float:
    T = abs(float(time_horizon))
    if T <= 0.0 or not np.all(np.isfinite(F)):
        return float("nan")
    C = F.T @ F
    lam_max = float(np.linalg.eigvalsh(C)[-1])
    if not np.isfinite(lam_max) or lam_max <= 0.0:
        return float("nan")
    return math.log(lam_max) / (2.0 * T)


def _plot_prediction_grid(
    fixture: _MapFixture,
    outputs: list[_EstimatorOutput],
    output_path: Path,
    *,
    title: str,
) -> None:
    panel_count = 1 + len(outputs)
    cols = min(4, panel_count)
    rows = int(math.ceil(panel_count / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3.7 * cols, 3.8 * rows),
        constrained_layout=True,
    )
    axes_flat = np.asarray(axes).ravel()

    all_points = [fixture.initial, fixture.final]
    all_points.extend(estimator.predicted for estimator in outputs)
    limits = _axis_limits(np.vstack([
        values[np.all(np.isfinite(values), axis=1)]
        for values in all_points
        if np.any(np.all(np.isfinite(values), axis=1))
    ]))
    center_index = outputs[0].center_index
    training_indices = outputs[0].training_indices

    ax = axes_flat[0]
    _style_axis(ax, limits)
    _draw_true_deformation(
        ax,
        fixture.initial,
        fixture.final,
        center_index=center_index,
        training_indices=training_indices,
    )
    ax.set_title(_true_map_title(fixture))

    for ax, estimator in zip(axes_flat[1:], outputs):
        _style_axis(ax, limits)
        _draw_prediction_panel(
            ax,
            fixture.final,
            estimator.predicted,
            center_index=estimator.center_index,
            training_indices=estimator.training_indices,
        )
        stats = _statistics_row(fixture, estimator)
        ax.set_title(estimator.label)
        _annotate_stats(ax, stats)

    for ax in axes_flat[1 + len(outputs):]:
        ax.axis("off")

    handles, labels = axes_flat[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        (
            f"{title}\n"
            f"Center {center_index}; trained on {training_indices.size} displayed "
            "non-center particles. Red x: predictions from this single fit."
        ),
        fontsize=13,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _draw_true_deformation(
    ax,
    initial: np.ndarray,
    final: np.ndarray,
    *,
    center_index: int,
    training_indices: np.ndarray,
) -> None:
    stride = max(1, initial.shape[0] // 180)
    ax.scatter(initial[:, 0], initial[:, 1], s=9, color="#8a8f98", alpha=0.55, label="initial")
    ax.scatter(final[:, 0], final[:, 1], s=10, color="#1f77b4", alpha=0.9, label="true final")
    ax.scatter(
        initial[training_indices, 0],
        initial[training_indices, 1],
        s=28,
        facecolors="none",
        edgecolors="#1f2937",
        linewidths=0.7,
        alpha=0.85,
        label="training particles",
    )
    ax.scatter(
        initial[center_index, 0],
        initial[center_index, 1],
        s=120,
        marker="*",
        color="#f2c94c",
        edgecolors="#1f2937",
        linewidths=0.8,
        label="analysis center",
        zorder=5,
    )
    ax.quiver(
        initial[::stride, 0],
        initial[::stride, 1],
        final[::stride, 0] - initial[::stride, 0],
        final[::stride, 1] - initial[::stride, 1],
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.002,
        color="#5b6472",
        alpha=0.35,
    )


def _true_map_title(fixture: _MapFixture) -> str:
    if fixture.deformation_family == "polynomial":
        return f"True {_ordinal_label(fixture.map_order).lower()} map"
    if fixture.deformation_family == "double_gyre":
        return "True Double Gyre flow map"
    return "True mixed analytic map"


def _draw_prediction_panel(
    ax,
    true_final: np.ndarray,
    predicted: np.ndarray,
    *,
    center_index: int,
    training_indices: np.ndarray,
) -> None:
    finite = np.all(np.isfinite(predicted), axis=1)
    finite[center_index] = False
    ax.scatter(true_final[:, 0], true_final[:, 1], s=10, color="#1f77b4", alpha=0.78, label="true")
    ax.scatter(
        true_final[training_indices, 0],
        true_final[training_indices, 1],
        s=28,
        facecolors="none",
        edgecolors="#1f2937",
        linewidths=0.7,
        alpha=0.85,
        label="training particles",
    )
    ax.scatter(
        true_final[center_index, 0],
        true_final[center_index, 1],
        s=120,
        marker="*",
        color="#f2c94c",
        edgecolors="#1f2937",
        linewidths=0.8,
        label="analysis center",
        zorder=5,
    )
    if np.any(finite):
        ax.scatter(
            predicted[finite, 0],
            predicted[finite, 1],
            s=16,
            marker="x",
            linewidths=0.8,
            color="#d62728",
            alpha=0.85,
            label="predicted",
        )
        errors = predicted[finite] - true_final[finite]
        stride = max(1, errors.shape[0] // 100)
        ax.quiver(
            true_final[finite][::stride, 0],
            true_final[finite][::stride, 1],
            errors[::stride, 0],
            errors[::stride, 1],
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.002,
            color="#d62728",
            alpha=0.28,
            label="error",
        )


def _annotate_stats(ax, stats: Mapping[str, Any]) -> None:
    kernel = stats.get("optimized_kernel")
    kernel_line = f"\n{kernel}" if isinstance(kernel, str) and kernel else ""
    ftle_line = ""
    if "ftle_error_abs" in stats:
        ftle_line = f"FTLE err {stats['ftle_error_abs']:.2e}\n"
    text = (
        f"RMSE {stats['prediction_rmse']:.2e}\n"
        f"F err {stats['F_error_fro']:.2e}\n"
        f"{ftle_line}"
        f"median {stats['prediction_median']:.2e}\n"
        f"p95 {stats['prediction_p95']:.2e}\n"
        f"center {stats['center_index']} | train {stats['training_neighbor_count']}\n"
        f"targets {stats['prediction_valid_fraction']:.0%}"
        f"{kernel_line}"
    )
    ax.text(
        0.03,
        0.97,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#d8dde6",
            "alpha": 0.88,
        },
    )


def _estimator_colors(estimators: tuple[tuple[str, str], ...]) -> dict[str, str]:
    base = {
        "regular_lgr": "#5b6472",
        "polynomial_order_2": "#4c78a8",
        "polynomial_order_3": "#72b7b2",
        "polynomial_order_4": "#f58518",
        "polynomial_order_5": "#54a24b",
        "anchored_gp": "#b279a2",
        "optimized_gp": "#e45756",
    }
    fallback = plt.get_cmap("tab20")
    colors: dict[str, str] = {}
    for idx, (key, _) in enumerate(estimators):
        colors[key] = base.get(key, fallback(idx % fallback.N))
    return colors


def _plot_residual_summary(
    stats: list[dict[str, Any]],
    output_path: Path,
    estimators: tuple[tuple[str, str], ...],
    *,
    deformation_family: str,
    map_order: int,
) -> None:
    labels = {key: label for key, label in estimators}
    colors = _estimator_colors(estimators)
    layouts = ("grid", "circle")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True, constrained_layout=True)
    for ax, layout in zip(axes, layouts):
        means = []
        stds = []
        for key, _ in estimators:
            values = np.array([
                row["prediction_rmse"]
                for row in stats
                if row["layout"] == layout and row["estimator"] == key
            ], dtype=float)
            finite = values[np.isfinite(values)]
            means.append(float(np.mean(finite)) if finite.size else np.nan)
            stds.append(float(np.std(finite)) if finite.size else np.nan)

        x = np.arange(len(estimators))
        y = np.maximum(np.asarray(means), 1.0e-15)
        yerr = np.asarray(stds)
        ax.bar(
            x,
            y,
            yerr=yerr,
            color=[colors[key] for key, _ in estimators],
            edgecolor="#2f343b",
            linewidth=0.7,
            capsize=3,
        )
        ax.set_title(_layout_title(layout))
        ax.set_yscale("log")
        finite_y = y[np.isfinite(y) & (y > 0.0)]
        finite_top = np.nanmax(y + np.where(np.isfinite(yerr), yerr, 0.0))
        if finite_y.size and np.isfinite(finite_top):
            ax.set_ylim(max(float(np.min(finite_y)) / 20.0, 1.0e-16), finite_top * 30.0)
        ax.set_xticks(x)
        ax.set_xticklabels([labels[key] for key, _ in estimators], rotation=30, ha="right")
        ax.set_ylabel("Prediction RMSE")
        ax.grid(axis="y", which="both", color="#d8dde6", linewidth=0.6, alpha=0.85)
        for idx, value in enumerate(means):
            if np.isfinite(value):
                ax.text(
                    idx,
                    max(value, 1.0e-15) * 1.35,
                    f"{value:.1e}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )
    fig.suptitle(
        f"Single-center prediction error across {_deformation_summary_label(deformation_family, map_order)}",
        fontsize=15,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_gradient_error_summary(
    stats: list[dict[str, Any]],
    output_path: Path,
    estimators: tuple[tuple[str, str], ...],
    *,
    deformation_family: str,
    map_order: int,
) -> None:
    labels = {key: label for key, label in estimators}
    colors = _estimator_colors(estimators)
    layouts = ("grid", "circle")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True, constrained_layout=True)
    for ax, layout in zip(axes, layouts):
        means = []
        stds = []
        for key, _ in estimators:
            values = np.array([
                row["F_error_fro"]
                for row in stats
                if row["layout"] == layout and row["estimator"] == key
            ], dtype=float)
            finite = values[np.isfinite(values)]
            means.append(float(np.mean(finite)) if finite.size else np.nan)
            stds.append(float(np.std(finite)) if finite.size else np.nan)

        x = np.arange(len(estimators))
        y = np.maximum(np.asarray(means), 1.0e-15)
        yerr = np.asarray(stds)
        ax.bar(
            x,
            y,
            yerr=yerr,
            color=[colors[key] for key, _ in estimators],
            edgecolor="#2f343b",
            linewidth=0.7,
            capsize=3,
        )
        ax.set_title(_layout_title(layout))
        ax.set_yscale("log")
        finite_y = y[np.isfinite(y) & (y > 0.0)]
        finite_top = np.nanmax(y + np.where(np.isfinite(yerr), yerr, 0.0))
        if finite_y.size and np.isfinite(finite_top):
            ax.set_ylim(max(float(np.min(finite_y)) / 20.0, 1.0e-16), finite_top * 30.0)
        ax.set_xticks(x)
        ax.set_xticklabels([labels[key] for key, _ in estimators], rotation=30, ha="right")
        ax.set_ylabel("F Frobenius Error")
        ax.grid(axis="y", which="both", color="#d8dde6", linewidth=0.6, alpha=0.85)
        for idx, value in enumerate(means):
            if np.isfinite(value):
                ax.text(
                    idx,
                    max(value, 1.0e-15) * 1.35,
                    f"{value:.1e}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )
    fig.suptitle(
        f"Central deformation-gradient error across {_deformation_summary_label(deformation_family, map_order)}",
        fontsize=15,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def _deformation_summary_label(deformation_family: str, map_order: int) -> str:
    if deformation_family == "polynomial":
        return f"{_ordinal_label(map_order).lower()} maps"
    if deformation_family == "double_gyre":
        return "Double Gyre local flow maps"
    return "mixed analytic maps"


def _style_axis(ax, limits: tuple[float, float, float, float]) -> None:
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(color="#e7ebf0", linewidth=0.6)


def _axis_limits(points: np.ndarray) -> tuple[float, float, float, float]:
    x_min, y_min = np.nanmin(points, axis=0)
    x_max, y_max = np.nanmax(points, axis=0)
    width = max(float(x_max - x_min), np.finfo(float).eps)
    height = max(float(y_max - y_min), np.finfo(float).eps)
    pad = 0.07 * max(width, height)
    return (
        float(x_min - pad),
        float(x_max + pad),
        float(y_min - pad),
        float(y_max + pad),
    )


def _write_stats_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary_markdown(path: Path, summary: Mapping[str, Any]) -> None:
    stats = summary["statistics"]
    analysis = summary["analysis"]
    config = summary["config"]
    map_order = int(summary["map_order"])
    max_regression_order = int(summary["max_regression_order"])
    estimators = [
        (str(item["key"]), str(item["label"]))
        for item in summary["estimators"]
    ]
    lines = [
        "# Nonlinear Order Benchmark",
        "",
        _summary_deformation_sentence(config, map_order),
        (
            f"Polynomial library regressions are included through "
            f"{_ordinal_label(max_regression_order)}."
        ),
        (
            f"Deformation family: `{config['deformation_family']}`; "
            f"preset: `{config['deformation_preset']}`; "
            f"nonlinear scale: `{config['nonlinear_scale']}`."
        ),
        "",
        "Analysis convention:",
        (
            f"- Grid case: {analysis['grid_particle_count']} particles are available; "
            "the one analysis center is the initial particle closest to the origin."
        ),
        (
            f"- Circle case: all {analysis['circle_particle_count']} particles are sampled "
            f"from an isotropic normal distribution with standard deviation "
            f"{analysis['circle_standard_deviation']:.6g}; the one analysis center is "
            "the sampled particle closest to the origin."
        ),
        "- Each estimator is fit once using that center and every displayed non-center particle.",
        "- Prediction errors are computed over all non-central target tracers.",
        "- Plotted red `x` markers are predictions from that one fitted local model; no averaging across analysis particles is used.",
        "- The gold star marks the analysis center and black outlines mark the training particles.",
        "",
        "| layout | estimator | particles | center index | training particles | mean RMSE | mean F error | mean relative F error | mean local RMS | target valid |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for layout in ("grid", "circle"):
        for key, label in estimators:
            rows = [
                row for row in stats
                if row["layout"] == layout and row["estimator"] == key
            ]
            rmse = np.asarray([row["prediction_rmse"] for row in rows], dtype=float)
            f_error = np.asarray([row["F_error_fro"] for row in rows], dtype=float)
            f_relative = np.asarray([row["F_relative_error"] for row in rows], dtype=float)
            local = np.asarray([row["local_rms_mean"] for row in rows], dtype=float)
            valid = np.asarray([row["prediction_valid_fraction"] for row in rows], dtype=float)
            particles = int(rows[0]["particle_count"]) if rows else 0
            center_index = int(rows[0]["center_index"]) if rows else -1
            training_neighbors = int(rows[0]["training_neighbor_count"]) if rows else 0
            lines.append(
                f"| {_layout_title(layout)} | {label} | {particles} | {center_index} | "
                f"{training_neighbors} | "
                f"{_nanmean(rmse):.6g} | "
                f"{_nanmean(f_error):.6g} | "
                f"{_nanmean(f_relative):.6g} | "
                f"{_nanmean(local):.6g} | "
                f"{_nanmean(valid):.3g} |"
            )
    lines.extend([
        "",
        "Figures:",
    ])
    for name, figure_path in summary["figures"].items():
        lines.append(f"- `{name}`: `{figure_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summary_deformation_sentence(config: Mapping[str, Any], map_order: int) -> str:
    if config["deformation_family"] == "polynomial":
        return (
            f"{_ordinal_label(map_order)} synthetic polynomial maps evaluated "
            "on a square grid and Gaussian circular cloud."
        )
    return (
        "Mixed analytic, non-polynomial maps evaluated on a square grid and "
        "Gaussian circular cloud."
    )


def _term_index(terms: tuple[tuple[int, ...], ...], term: tuple[int, ...]) -> int:
    return terms.index(term)


def _unit_term(axis: int) -> tuple[int, int]:
    if axis == 0:
        return (1, 0)
    if axis == 1:
        return (0, 1)
    raise ValueError("axis is out of bounds")


def _ordinal_label(order: int) -> str:
    if 10 <= order % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(order % 10, "th")
    return f"{order}{suffix} order"


def _layout_title(layout: str) -> str:
    if layout == "circle":
        return "Gaussian cloud"
    return layout.title()


def _fraction_true(mask: np.ndarray) -> float:
    if mask.size == 0:
        return 0.0
    return float(np.mean(np.asarray(mask, dtype=bool)))


def _rms(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(finite**2)))


def _nanmean(values: np.ndarray | None) -> float:
    if values is None or not np.any(np.isfinite(values)):
        return float("nan")
    return float(np.nanmean(values))


def _nanmedian(values: np.ndarray | None) -> float:
    if values is None or not np.any(np.isfinite(values)):
        return float("nan")
    return float(np.nanmedian(values))


def _nanpercentile(values: np.ndarray | None, percentile: float) -> float:
    if values is None or not np.any(np.isfinite(values)):
        return float("nan")
    return float(np.nanpercentile(values, percentile))


def _nanmax(values: np.ndarray | None) -> float:
    if values is None or not np.any(np.isfinite(values)):
        return float("nan")
    return float(np.nanmax(values))


def _nanmean_sqrt(values: np.ndarray | None) -> float:
    if values is None or not np.any(np.isfinite(values)):
        return float("nan")
    finite = values[np.isfinite(values) & (values >= 0.0)]
    return float(np.mean(np.sqrt(finite))) if finite.size else float("nan")


def _nanmean_sqrt_sum(values: np.ndarray | None) -> float:
    if values is None or not np.any(np.isfinite(values)):
        return float("nan")
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr) & (arr >= 0.0)
    axes = tuple(range(2, arr.ndim))
    count = np.sum(finite, axis=axes)
    total = np.sum(np.where(finite, arr, 0.0), axis=axes)
    valid = count > 0
    return float(np.mean(np.sqrt(total[valid]))) if np.any(valid) else float("nan")
