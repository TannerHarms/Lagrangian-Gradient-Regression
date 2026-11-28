"""Generate an LGR experiment dataset from a JSON config."""

from __future__ import annotations

import argparse

from lgr.experiments import generate_dataset_from_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Dataset config JSON path.")
    parser.add_argument("--output-dir", required=True, help="Dataset output directory.")
    args = parser.parse_args()

    artifact = generate_dataset_from_config(args.config, args.output_dir)
    print(artifact.npz_path)


if __name__ == "__main__":
    main()
