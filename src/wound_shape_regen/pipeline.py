from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .core import (
    AnalysisConfig,
    association_summary,
    condition_summary,
    measure_manifest,
    summarize_samples,
)
from .plots import (
    plot_deformation_onset,
    plot_representative_masks,
    plot_trajectories,
)


def load_config(path: Path) -> AnalysisConfig:
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return AnalysisConfig(**raw)


def analyze_dataset(
    manifest: pd.DataFrame,
    base_dir: Path,
    config: AnalysisConfig,
) -> dict[str, Any]:
    measured = measure_manifest(manifest, base_dir, config)
    samples = summarize_samples(measured, config)
    conditions = condition_summary(samples)
    associations = association_summary(samples)
    return {
        "measured": measured,
        "samples": samples,
        "conditions": conditions,
        "associations": associations,
    }


def _write_report(results: dict[str, Any], output_path: Path) -> None:
    measured = results["measured"]
    samples = results["samples"]
    conditions = results["conditions"]
    associations = results["associations"]

    lines = [
        "# Wound-shape regeneration companion report",
        "",
        "The bundled images are synthetic demonstration masks.",
        "This workflow is a topic-aligned engineering prototype, not a",
        "reproduction of a published experiment.",
        "",
        "## Summary",
        "",
        f"- Samples analyzed: **{samples['sample_id'].nunique()}**",
        f"- Time-series masks measured: **{len(measured)}**",
        f"- Conditions: **{', '.join(sorted(samples['condition'].unique()))}**",
        "",
        "## Condition-level summary",
        "",
        conditions.to_markdown(index=False),
        "",
        "## Deformation/regeneration associations",
        "",
        associations.to_markdown(index=False),
        "",
        "## Sample-level results",
        "",
        samples.to_markdown(index=False),
        "",
        "## Scientific caution",
        "",
        "The deformation index is a transparent shape descriptor, not a direct",
        "measurement of tissue stress. Marker-onset thresholds, segmentation",
        "quality, pixel calibration, biological replicates, and the laboratory's",
        "statistical plan must be reviewed before biological interpretation.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def save_results(results: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    results["measured"].to_csv(
        output_dir / "wound_shape_timeseries.csv", index=False
    )
    results["samples"].to_csv(
        output_dir / "sample_regeneration_summary.csv", index=False
    )
    results["conditions"].to_csv(
        output_dir / "condition_summary.csv", index=False
    )
    results["associations"].to_csv(
        output_dir / "association_summary.csv", index=False
    )

    plot_trajectories(
        results["measured"],
        "normalized_area",
        "Normalized wound area",
        "Wound closure trajectories",
        output_dir / "wound_closure_trajectories.png",
    )
    plot_trajectories(
        results["measured"],
        "deformation_change",
        "Change in deformation index",
        "Wound-shape deformation trajectories",
        output_dir / "deformation_trajectories.png",
    )
    if "marker_intensity" in results["measured"].columns:
        plot_trajectories(
            results["measured"],
            "marker_intensity",
            "Marker intensity",
            "Regeneration-marker trajectories",
            output_dir / "marker_trajectories.png",
        )
        plot_deformation_onset(
            results["samples"],
            output_dir / "deformation_vs_marker_onset.png",
        )

    plot_representative_masks(
        results["measured"],
        output_dir / "representative_masks.png",
    )
    _write_report(results, output_dir / "report.md")


def run_from_paths(
    manifest_path: Path,
    config_path: Path,
    output_dir: Path,
) -> None:
    config = load_config(config_path)
    manifest = pd.read_csv(manifest_path)
    results = analyze_dataset(manifest, manifest_path.parent, config)
    save_results(results, output_dir)
