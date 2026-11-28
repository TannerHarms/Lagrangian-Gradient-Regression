"""Create notebook-friendly summaries for an LGR experiment result artifact."""

from __future__ import annotations

import argparse

from lgr.experiments import make_notebook_inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="Result NPZ or JSON artifact path.")
    parser.add_argument("--output-dir", required=True, help="Notebook summary output directory.")
    args = parser.parse_args()

    output = make_notebook_inputs(args.results, args.output_dir)
    print(output)


if __name__ == "__main__":
    main()
