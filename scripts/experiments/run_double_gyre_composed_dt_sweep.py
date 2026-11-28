"""Run a Double Gyre composed-regression dt sweep."""

from __future__ import annotations

import argparse

from lgr.experiments import run_double_gyre_composed_dt_sweep_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="Benchmark artifact directory.")
    parser.add_argument(
        "--dt-values",
        nargs="+",
        type=float,
        default=(0.1, 0.25, 0.5, 1.0),
        help="Composition time steps. Each value must divide T exactly.",
    )
    parser.add_argument("--center-count", type=int, default=10)
    parser.add_argument("--center-seed", type=int, default=202)
    parser.add_argument(
        "--center-margin",
        type=float,
        default=None,
        help="Initial-center sampling margin. Defaults to neighborhood radius.",
    )
    parser.add_argument("--particle-count", type=int, default=25)
    parser.add_argument("--neighborhood-radius", type=float, default=0.15)
    parser.add_argument("--T", type=float, default=15.0)
    parser.add_argument("--run-seed", type=int, default=41)
    parser.add_argument("--baseline-radius", type=float, default=1.0e-5)
    parser.add_argument(
        "--polynomial-orders",
        nargs="+",
        type=int,
        default=(2, 4),
        help="Coordinate polynomial regression orders.",
    )
    parser.add_argument("--gp-kernel-length-scale", type=float, default=2.0)
    parser.add_argument("--gp-regularization", type=float, default=1.0e-8)
    parser.add_argument("--condition-threshold", type=float, default=1.0e14)
    parser.add_argument("--flow-A", type=float, default=None)
    parser.add_argument("--flow-epsilon", type=float, default=None)
    parser.add_argument("--flow-omega", type=float, default=None)
    parser.add_argument("--method", default="RK45")
    parser.add_argument("--rtol", type=float, default=1.0e-9)
    parser.add_argument("--atol", type=float, default=1.0e-11)
    parser.add_argument(
        "--max-step",
        type=float,
        default=0.02,
        help="Integrator maximum step. Use nonpositive to omit.",
    )
    parser.add_argument("--n-jobs", type=int, default=1)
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
    summary = run_double_gyre_composed_dt_sweep_benchmark(
        args.output_dir,
        dt_values=args.dt_values,
        center_count=args.center_count,
        center_seed=args.center_seed,
        center_margin=args.center_margin,
        particle_count=args.particle_count,
        neighborhood_radius=args.neighborhood_radius,
        T=args.T,
        run_seed=args.run_seed,
        baseline_radius=args.baseline_radius,
        polynomial_orders=args.polynomial_orders,
        gp_kernel_length_scale=args.gp_kernel_length_scale,
        gp_regularization=args.gp_regularization,
        condition_threshold=args.condition_threshold,
        flow_parameters=flow_parameters,
        method=args.method,
        rtol=args.rtol,
        atol=args.atol,
        max_step=None if args.max_step <= 0.0 else args.max_step,
        n_jobs=args.n_jobs,
    )
    print(summary["summary_json"])


if __name__ == "__main__":
    main()
