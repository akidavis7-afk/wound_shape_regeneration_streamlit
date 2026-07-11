from __future__ import annotations

import argparse
from pathlib import Path

from wound_shape_regen.demo import generate_demo_dataset
from wound_shape_regen.pipeline import run_from_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure wound-shape deformation and regeneration timing "
            "from binary-mask time series."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate-demo")
    generate.add_argument("--output-dir", type=Path, default=Path("data/demo"))

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--manifest", type=Path, required=True)
    analyze.add_argument("--config", type=Path, required=True)
    analyze.add_argument("--output-dir", type=Path, required=True)

    demo = subparsers.add_parser("demo")
    demo.add_argument("--data-dir", type=Path, default=Path("data/demo"))
    demo.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    demo.add_argument("--output-dir", type=Path, default=Path("results/demo"))
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "generate-demo":
        generate_demo_dataset(args.output_dir)
        print(f"Synthetic demonstration written to {args.output_dir}")
        return

    if args.command == "analyze":
        run_from_paths(args.manifest, args.config, args.output_dir)
        print(f"Analysis complete: {args.output_dir}")
        return

    if args.command == "demo":
        generate_demo_dataset(args.data_dir)
        run_from_paths(
            args.data_dir / "manifest.csv",
            args.config,
            args.output_dir,
        )
        print(f"Demo complete: {args.output_dir}")
        return


if __name__ == "__main__":
    main()
