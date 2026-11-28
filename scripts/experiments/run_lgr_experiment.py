"""Run an LGR experiment from a dataset artifact and JSON config."""

from __future__ import annotations

import argparse

from lgr.experiments import run_lgr_experiment_from_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Model/evaluation config JSON path.")
    parser.add_argument("--dataset", required=True, help="Dataset NPZ or JSON artifact path.")
    parser.add_argument("--output-dir", required=True, help="Result output directory.")
    args = parser.parse_args()

    artifact = run_lgr_experiment_from_config(args.config, args.dataset, args.output_dir)
    print(artifact.npz_path)


if __name__ == "__main__":
    main()
