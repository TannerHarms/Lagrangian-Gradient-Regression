"""Run the composed Double Gyre regression/EDMD benchmark."""

from __future__ import annotations

import argparse

from lgr.experiments import run_double_gyre_composed_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="Benchmark artifact directory.")
    parser.add_argument(
        "--center",
        nargs=2,
        type=float,
        default=(1.0, 0.5),
        metavar=("X", "Y"),
        help="Central trajectory initial condition.",
    )
    parser.add_argument("--particle-count", type=int, default=25, help="Local particle count including center.")
    parser.add_argument("--neighborhood-radius", type=float, default=0.15, help="Local resampling radius.")
    parser.add_argument("--T", type=float, default=15.0, help="Total integration time.")
    parser.add_argument("--dt", type=float, default=0.5, help="Composition time step.")
    parser.add_argument("--seed", type=int, default=41, help="Local cloud resampling seed.")
    parser.add_argument(
        "--baseline-radius",
        type=float,
        default=1.0e-5,
        help="No-resampling finite-difference reference step.",
    )
    parser.add_argument(
        "--polynomial-orders",
        nargs="+",
        type=int,
        default=(2, 4),
        help="Coordinate polynomial regression orders.",
    )
    parser.add_argument(
        "--include-standard-lgr",
        action="store_true",
        help="Include the stable first-order pseudoinverse LGR chain.",
    )
    parser.add_argument(
        "--edmd-orders",
        nargs="+",
        type=int,
        default=(2, 4),
        help="Polynomial EDMD observable orders.",
    )
    parser.add_argument(
        "--skip-edmd",
        action="store_true",
        help="Do not fit EDMD/Koopman observable-composition methods.",
    )
    parser.add_argument("--edmd-regularization", type=float, default=1.0e-8)
    parser.add_argument(
        "--edmd-feature-scale",
        type=float,
        default=None,
        help="Scale used in polynomial EDMD features. Defaults to neighborhood radius.",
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
    summary = run_double_gyre_composed_benchmark(
        args.output_dir,
        center=args.center,
        particle_count=args.particle_count,
        neighborhood_radius=args.neighborhood_radius,
        T=args.T,
        dt=args.dt,
        seed=args.seed,
        baseline_radius=args.baseline_radius,
        polynomial_orders=args.polynomial_orders,
        include_standard_lgr=args.include_standard_lgr,
        edmd_orders=() if args.skip_edmd else args.edmd_orders,
        edmd_regularization=args.edmd_regularization,
        edmd_feature_scale=args.edmd_feature_scale,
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
