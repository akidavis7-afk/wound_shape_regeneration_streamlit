from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from wound_shape_regen.core import (
    AnalysisConfig,
    measure_manifest,
    measure_mask,
)


def test_circle_has_near_unit_aspect_ratio():
    y, x = np.mgrid[0:100, 0:100]
    mask = (x - 50) ** 2 + (y - 50) ** 2 <= 20**2
    metrics = measure_mask(mask, 1.0, 50)
    assert abs(metrics["aspect_ratio"] - 1.0) < 0.05
    assert metrics["circularity"] > 0.5


def test_ellipse_is_more_deformed_than_circle():
    y, x = np.mgrid[0:120, 0:120]
    circle = (x - 60) ** 2 + (y - 60) ** 2 <= 20**2
    ellipse = ((x - 60) / 32) ** 2 + ((y - 60) / 12) ** 2 <= 1
    circle_metrics = measure_mask(circle, 1.0, 50)
    ellipse_metrics = measure_mask(ellipse, 1.0, 50)
    assert ellipse_metrics["aspect_ratio"] > circle_metrics["aspect_ratio"]
    assert (
        ellipse_metrics["deformation_index"]
        > circle_metrics["deformation_index"]
    )


def test_manifest_measurement(tmp_path: Path):
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:44, 16:48] = 255
    Image.fromarray(mask).save(mask_dir / "a.png")

    manifest = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "time_min": 0,
                "condition": "control",
                "replicate": 1,
                "mask_path": "masks/a.png",
                "marker_intensity": 1.0,
            }
        ]
    )
    result = measure_manifest(
        manifest,
        tmp_path,
        AnalysisConfig(minimum_object_area_px=20),
    )
    assert len(result) == 1
    assert result.iloc[0]["area_px"] > 0
    assert result.iloc[0]["normalized_area"] == 1.0
