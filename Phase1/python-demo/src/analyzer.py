"""Core functions for inspecting the demo image dataset."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError


VALID_LABELS = {"landscape", "portrait", "square"}


def orientation(width: int, height: int) -> str:
    """Return an orientation label for an image size."""
    if width > height:
        return "landscape"
    if width < height:
        return "portrait"
    return "square"


def load_annotations(csv_path: Path) -> list[dict[str, str]]:
    """Load annotations and reject malformed or duplicated rows."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {csv_path}")

    with csv_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["filename", "label"]:
            raise ValueError("CSV header must be exactly: filename,label")

        rows: list[dict[str, str]] = []
        seen: set[str] = set()
        for line_number, row in enumerate(reader, start=2):
            filename = (row.get("filename") or "").strip()
            label = (row.get("label") or "").strip().lower()
            if not filename or not label:
                raise ValueError(f"Empty filename or label on CSV line {line_number}")
            if filename in seen:
                raise ValueError(f"Duplicate filename on CSV line {line_number}: {filename}")
            if label not in VALID_LABELS:
                raise ValueError(f"Unknown label on CSV line {line_number}: {label}")
            seen.add(filename)
            rows.append({"filename": filename, "label": label})

    if not rows:
        raise ValueError("Annotation file contains no data rows")
    return rows


def inspect_dataset(image_dir: Path, annotations: list[dict[str, str]]) -> dict:
    """Inspect annotated images and return a JSON-serializable report."""
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Image directory not found: {image_dir}")

    records = []
    problems = []
    for annotation in annotations:
        filename = annotation["filename"]
        expected_label = annotation["label"]
        image_path = image_dir / filename
        if not image_path.is_file():
            problems.append({"filename": filename, "problem": "missing image"})
            continue

        try:
            with Image.open(image_path) as image:
                image.load()
                width, height = image.size
        except (OSError, UnidentifiedImageError) as error:
            problems.append(
                {"filename": filename, "problem": f"unreadable image: {error}"}
            )
            continue

        actual_label = orientation(width, height)
        if actual_label != expected_label:
            problems.append(
                {
                    "filename": filename,
                    "problem": "label does not match image orientation",
                    "expected": expected_label,
                    "actual": actual_label,
                }
            )

        records.append(
            {
                "filename": filename,
                "label": expected_label,
                "width": width,
                "height": height,
                "aspect_ratio": width / height,
            }
        )

    if not records:
        raise ValueError("No readable images were found")

    widths = np.array([record["width"] for record in records], dtype=float)
    heights = np.array([record["height"] for record in records], dtype=float)
    ratios = np.array([record["aspect_ratio"] for record in records], dtype=float)
    label_counts = Counter(record["label"] for record in records)

    return {
        "summary": {
            "annotated_images": len(annotations),
            "readable_images": len(records),
            "problem_count": len(problems),
            "label_counts": dict(sorted(label_counts.items())),
            "width": _statistics(widths),
            "height": _statistics(heights),
            "aspect_ratio": _statistics(ratios),
        },
        "problems": problems,
        "images": records,
    }


def _statistics(values: np.ndarray) -> dict[str, float]:
    return {
        "min": round(float(np.min(values)), 3),
        "max": round(float(np.max(values)), 3),
        "mean": round(float(np.mean(values)), 3),
        "median": round(float(np.median(values)), 3),
    }


def save_report(report: dict, output_path: Path) -> None:
    """Write a report as formatted UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)


def save_figure(report: dict, output_path: Path) -> None:
    """Create a three-panel overview figure from the report."""
    labels = list(report["summary"]["label_counts"])
    counts = [report["summary"]["label_counts"][label] for label in labels]
    widths = np.array([image["width"] for image in report["images"]])
    heights = np.array([image["height"] for image in report["images"]])
    ratios = np.array([image["aspect_ratio"] for image in report["images"]])

    figure, axes = plt.subplots(1, 3, figsize=(13, 4))

    axes[0].bar(labels, counts, color=["#4C78A8", "#F58518", "#54A24B"])
    axes[0].set_title("Images per label")
    axes[0].set_ylabel("Count")

    axes[1].scatter(widths, heights, alpha=0.75, color="#4C78A8")
    axes[1].set_title("Image dimensions")
    axes[1].set_xlabel("Width (px)")
    axes[1].set_ylabel("Height (px)")
    axes[1].grid(alpha=0.25)

    axes[2].hist(ratios, bins=9, color="#E45756", edgecolor="white")
    axes[2].set_title("Aspect-ratio distribution")
    axes[2].set_xlabel("Width / height")
    axes[2].set_ylabel("Count")

    figure.suptitle("Demo Dataset Overview", fontsize=14)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
