"""Generate static figures for an LGR experiment result artifact."""

from __future__ import annotations

import argparse

from lgr.experiments import make_figures_from_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Figure config JSON path.")
    parser.add_argument("--results", required=True, help="Result NPZ or JSON artifact path.")
    parser.add_argument("--output-dir", required=True, help="Figure output directory.")
    args = parser.parse_args()

    summary = make_figures_from_config(args.config, args.results, args.output_dir)
    print(summary["figures"])


if __name__ == "__main__":
    main()
