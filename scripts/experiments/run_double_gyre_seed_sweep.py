"""Run a multi-seed local Double Gyre regression benchmark."""

from __future__ import annotations

import argparse

from lgr.experiments import run_double_gyre_seed_sweep_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="Benchmark artifact directory.")
    parser.add_argument("--seed-count", type=int, default=32, help="Number of random local clouds.")
    parser.add_argument("--seed-start", type=int, default=0, help="First cloud-sampling seed.")
    parser.add_argument(
        "--sample-seed-index",
        type=int,
        default=0,
        help="Which seed index writes the single deformation/prediction figure.",
    )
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
        default=15,
        help="Displayed local-cloud particle count, including the inserted center particle.",
    )
    parser.add_argument(
        "--neighborhood-radius",
        type=float,
        default=0.15,
        help="Radius of the local random cloud around the center.",
    )
    parser.add_argument("--T", type=float, default=15.0, help="Integration time horizon.")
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
        help="Reference deformation-gradient method.",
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
        default=1.0e-5,
        help="Finite-difference step or centered grid radius.",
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
        default=6,
        help="Highest polynomial kernel degree considered by the optimized GP.",
    )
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
        help="First random seed for synthetic noise. Defaults to cloud seed + 1009.",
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
    parser.add_argument("--n-jobs", type=int, default=1, help="Number of trajectory-integration workers per seed.")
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
    summary = run_double_gyre_seed_sweep_benchmark(
        args.output_dir,
        seed_count=args.seed_count,
        seed_start=args.seed_start,
        sample_seed_index=args.sample_seed_index,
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
