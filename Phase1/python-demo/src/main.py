"""Command-line entry point for the image dataset analyzer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analyzer import inspect_dataset, load_annotations, save_figure, save_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect image dimensions, labels, and dataset integrity."
    )
    parser.add_argument(
        "--image-dir", type=Path, default=Path("data/images"), help="Image directory"
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/annotations.csv"),
        help="CSV annotation file",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results"), help="Output directory"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        annotations = load_annotations(args.annotations)
        report = inspect_dataset(args.image_dir, annotations)
        report_path = args.output_dir / "dataset_report.json"
        figure_path = args.output_dir / "dataset_overview.png"
        save_report(report, report_path)
        save_figure(report, figure_path)
    except (FileNotFoundError, NotADirectoryError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    summary = report["summary"]
    print(f"Analyzed {summary['readable_images']} readable images.")
    print(f"Found {summary['problem_count']} problem(s).")
    print(f"Report: {report_path}")
    print(f"Figure: {figure_path}")
    return 0 if summary["problem_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
