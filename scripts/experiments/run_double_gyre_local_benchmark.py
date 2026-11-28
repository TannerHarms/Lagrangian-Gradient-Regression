"""Run the local Double Gyre nonlinear-regression benchmark."""

from __future__ import annotations

import argparse

from lgr.experiments import run_double_gyre_local_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="Benchmark artifact directory.")
    parser.add_argument(
        "--center",
        nargs=2,
        type=float,
        default=(1.0, 0.5),
        metavar=("X", "Y"),
        help="Analysis-center location in the Double Gyre [0, 2] x [0, 1] domain.",
    )
    parser.add_argument(
        "--particle-count",
        type=int,
        default=120,
        help="Displayed local-cloud particle count, including the inserted center particle.",
    )
    parser.add_argument(
        "--neighborhood-radius",
        type=float,
        default=0.15,
        help="Radius of the local random cloud around the center.",
    )
    parser.add_argument("--T", type=float, default=5.0, help="Integration time horizon.")
    parser.add_argument(
        "--time-count",
        type=int,
        default=2,
        help="Number of saved trajectory times. Endpoint regressions use first and last.",
    )
    parser.add_argument(
        "--baseline-method",
        choices=["finite_difference", "grid_affine"],
        default="finite_difference",
        help="Reference deformation-gradient method. finite_difference uses center plus x/y +/- baseline-radius.",
    )
    parser.add_argument(
        "--baseline-grid-size",
        type=int,
        default=21,
        help="Odd number of fine baseline-grid particles per axis for --baseline-method grid_affine.",
    )
    parser.add_argument(
        "--baseline-radius",
        type=float,
        default=None,
        help="Finite-difference step or centered grid radius. Defaults to 0.005.",
    )
    parser.add_argument(
        "--max-regression-order",
        type=int,
        default=4,
        help="Highest explicit polynomial library regression order to include.",
    )
    parser.add_argument(
        "--optimized-gp-max-degree",
        type=int,
        default=None,
        help="Highest polynomial kernel degree considered by the optimized GP. Defaults to max(6, regression order).",
    )
    parser.add_argument("--seed", type=int, default=23, help="Random seed for local-cloud sampling.")
    parser.add_argument("--flow-A", type=float, default=None, help="Double Gyre A parameter override.")
    parser.add_argument(
        "--flow-epsilon",
        type=float,
        default=None,
        help="Double Gyre epsilon parameter override.",
    )
    parser.add_argument(
        "--flow-omega",
        type=float,
        default=None,
        help="Double Gyre omega parameter override.",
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
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.0,
        help="Gaussian synthetic observation-noise standard deviation.",
    )
    parser.add_argument(
        "--noise-mode",
        choices=["none", "final", "all"],
        default="final",
        help="Which saved trajectory times receive synthetic noise.",
    )
    parser.add_argument(
        "--noise-seed",
        type=int,
        default=None,
        help="Random seed for synthetic noise. Defaults to seed + 1009.",
    )
    parser.add_argument("--method", default="RK45", help="solve_ivp integration method.")
    parser.add_argument("--rtol", type=float, default=1.0e-9, help="Integrator relative tolerance.")
    parser.add_argument("--atol", type=float, default=1.0e-11, help="Integrator absolute tolerance.")
    parser.add_argument(
        "--max-step",
        type=float,
        default=0.02,
        help="Integrator maximum step. Use a nonpositive value to omit the option.",
    )
    parser.add_argument("--n-jobs", type=int, default=1, help="Number of trajectory-integration workers.")
    args = parser.parse_args()

    flow_parameters = {
        key: value
        for key, value in {
            "A": args.flow_A,
            "epsilon": args.flow_epsilon,
            "omega": args.flow_omega,
        }.items()
        if value is not None
    }
    summary = run_double_gyre_local_benchmark(
        args.output_dir,
        center=args.center,
        particle_count=args.particle_count,
        neighborhood_radius=args.neighborhood_radius,
        T=args.T,
        time_count=args.time_count,
        baseline_method=args.baseline_method,
        baseline_grid_size=args.baseline_grid_size,
        baseline_radius=args.baseline_radius,
        max_regression_order=args.max_regression_order,
        optimized_gp_max_degree=args.optimized_gp_max_degree,
        seed=args.seed,
        flow_parameters=flow_parameters,
        gp_kernel_length_scale=args.gp_kernel_length_scale,
        gp_regularization=args.gp_regularization,
        condition_threshold=args.condition_threshold,
        noise_std=args.noise_std,
        noise_mode=args.noise_mode,
        noise_seed=args.noise_seed,
        method=args.method,
        rtol=args.rtol,
        atol=args.atol,
        max_step=None if args.max_step <= 0.0 else args.max_step,
        n_jobs=args.n_jobs,
    )
    print(summary["summary_json"])


if __name__ == "__main__":
    main()
