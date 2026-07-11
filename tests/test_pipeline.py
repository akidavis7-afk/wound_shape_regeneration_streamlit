from pathlib import Path

import pandas as pd

from wound_shape_regen.core import AnalysisConfig
from wound_shape_regen.demo import generate_demo_dataset
from wound_shape_regen.pipeline import analyze_dataset, save_results


def test_demo_pipeline(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "results"
    generate_demo_dataset(data_dir, seed=123, samples_per_condition=3)

    manifest = pd.read_csv(data_dir / "manifest.csv")
    results = analyze_dataset(
        manifest,
        data_dir,
        AnalysisConfig(),
    )
    save_results(results, output_dir)

    expected = [
        "wound_shape_timeseries.csv",
        "sample_regeneration_summary.csv",
        "condition_summary.csv",
        "association_summary.csv",
        "wound_closure_trajectories.png",
        "deformation_trajectories.png",
        "marker_trajectories.png",
        "deformation_vs_marker_onset.png",
        "representative_masks.png",
        "report.md",
    ]
    for filename in expected:
        assert (output_dir / filename).exists()

    assert len(results["samples"]) == 6
    assert set(results["samples"]["condition"]) == {
        "control",
        "mechanically_deformed",
    }
