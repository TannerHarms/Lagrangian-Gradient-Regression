"""Run the nonlinear regression order comparison benchmark."""

from __future__ import annotations

import argparse

from lgr.experiments import run_nonlinear_order_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="Benchmark artifact directory.")
    parser.add_argument(
        "--map-order",
        type=int,
        default=5,
        help="Polynomial order of the synthetic deformation map.",
    )
    parser.add_argument(
        "--max-regression-order",
        type=int,
        default=5,
        help="Highest explicit polynomial library regression order to include.",
    )
    parser.add_argument(
        "--optimized-gp-max-degree",
        type=int,
        default=None,
        help="Highest polynomial kernel degree considered by the optimized GP. Defaults to --map-order.",
    )
    parser.add_argument("--map-count", type=int, default=5, help="Number of random deformation maps.")
    parser.add_argument(
        "--sample-map-count",
        type=int,
        default=1,
        help="Number of map instances per layout to save as prediction-grid figures.",
    )
    parser.add_argument("--grid-size", type=int, default=11, help="Square grid points per axis.")
    parser.add_argument("--circle-count", type=int, default=120, help="Gaussian cloud particle count.")
    parser.add_argument("--radius", type=float, default=0.9, help="Initial cloud radius or grid half-width.")
    parser.add_argument(
        "--circle-std",
        type=float,
        default=None,
        help="Standard deviation for each coordinate of the Gaussian circular cloud. Defaults to radius / 3.",
    )
    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=None,
        help="Compatibility option; ignored because all displayed non-center particles train the central fit.",
    )
    parser.add_argument("--seed", type=int, default=11, help="Random seed for map coefficients.")
    parser.add_argument(
        "--deformation-family",
        choices=["polynomial", "mixed_analytic"],
        default="polynomial",
        help="Ground-truth deformation family.",
    )
    parser.add_argument(
        "--deformation-preset",
        choices=["standard", "dramatic"],
        default="standard",
        help="Synthetic map intensity preset. 'dramatic' adds stronger stretch, shear, and top-order distortion.",
    )
    parser.add_argument(
        "--nonlinear-scale",
        type=float,
        default=0.12,
        help="Magnitude of generated nonlinear coefficients.",
    )
    parser.add_argument(
        "--gp-kernel-length-scale",
        type=float,
        default=2.0,
        help="Anchored RBF GP kernel length scale in scaled coordinates.",
    )
    parser.add_argument(
        "--gp-regularization",
        type=float,
        default=1.0e-8,
        help="Anchored GP ridge/noise regularization.",
    )
    parser.add_argument(
        "--condition-threshold",
        type=float,
        default=1.0e14,
        help="Maximum accepted local solve condition number.",
    )
    args = parser.parse_args()

    summary = run_nonlinear_order_benchmark(
        args.output_dir,
        map_order=args.map_order,
        max_regression_order=args.max_regression_order,
        optimized_gp_max_degree=args.optimized_gp_max_degree,
        map_count=args.map_count,
        sample_map_count=args.sample_map_count,
        grid_size=args.grid_size,
        circle_count=args.circle_count,
        radius=args.radius,
        circle_std=args.circle_std,
        k_neighbors=args.k_neighbors,
        seed=args.seed,
        deformation_family=args.deformation_family,
        deformation_preset=args.deformation_preset,
        nonlinear_scale=args.nonlinear_scale,
        gp_kernel_length_scale=args.gp_kernel_length_scale,
        gp_regularization=args.gp_regularization,
        condition_threshold=args.condition_threshold,
    )
    print(summary["summary_json"])


if __name__ == "__main__":
    main()
