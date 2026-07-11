from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def _ellipse_mask(
    height: int,
    width: int,
    center_y: float,
    center_x: float,
    radius_y: float,
    radius_x: float,
    angle_rad: float,
    edge_wave: float,
) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    x_centered = x - center_x
    y_centered = y - center_y

    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    x_rot = cos_angle * x_centered + sin_angle * y_centered
    y_rot = -sin_angle * x_centered + cos_angle * y_centered

    theta = np.arctan2(
        y_rot / max(radius_y, 1e-6),
        x_rot / max(radius_x, 1e-6),
    )
    radial_wave = 1.0 + edge_wave * np.sin(3 * theta)
    normalized = (
        (x_rot / (radius_x * radial_wave)) ** 2
        + (y_rot / (radius_y * radial_wave)) ** 2
    )
    return normalized <= 1.0


def generate_demo_dataset(
    output_dir: Path,
    seed: int = 20260710,
    samples_per_condition: int = 8,
) -> None:
    rng = np.random.default_rng(seed)
    masks_dir = output_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    times = np.arange(0, 121, 10, dtype=float)
    rows: list[dict[str, object]] = []

    for condition in ["control", "mechanically_deformed"]:
        for replicate in range(1, samples_per_condition + 1):
            sample_id = f"{condition[:4]}_{replicate:02d}"
            initial_radius = 23.0 + rng.normal(0, 1.8)
            center_y = 64.0 + rng.normal(0, 1.0)
            center_x = 64.0 + rng.normal(0, 1.0)
            orientation = rng.uniform(-0.35, 0.35)

            if condition == "mechanically_deformed":
                deformation_peak = 0.70 + rng.normal(0, 0.08)
                deformation_time = 30.0 + rng.normal(0, 4.0)
                marker_onset = 47.0 + rng.normal(0, 5.0)
                closure_midpoint = 72.0 + rng.normal(0, 6.0)
            else:
                deformation_peak = 0.20 + rng.normal(0, 0.04)
                deformation_time = 35.0 + rng.normal(0, 5.0)
                marker_onset = 78.0 + rng.normal(0, 7.0)
                closure_midpoint = 92.0 + rng.normal(0, 7.0)

            for time_min in times:
                closure_progress = 1.0 / (
                    1.0 + np.exp(-(time_min - closure_midpoint) / 18.0)
                )
                radius_scale = 1.0 - 0.73 * closure_progress

                deformation = deformation_peak * np.exp(
                    -0.5 * ((time_min - deformation_time) / 15.0) ** 2
                )
                radius_x = max(4.0, initial_radius * radius_scale * (1 + deformation))
                radius_y = max(
                    4.0,
                    initial_radius
                    * radius_scale
                    / max(1 + deformation, 1e-6),
                )
                edge_wave = (
                    0.05 * deformation
                    + 0.01 * rng.normal()
                )

                mask = _ellipse_mask(
                    128,
                    128,
                    center_y,
                    center_x,
                    radius_y,
                    radius_x,
                    orientation,
                    edge_wave,
                )
                filename = f"{sample_id}_t{int(time_min):03d}.png"
                Image.fromarray((mask.astype(np.uint8) * 255)).save(
                    masks_dir / filename
                )

                marker_intensity = (
                    1.0
                    + 1.8 / (1 + np.exp(-(time_min - marker_onset) / 5.5))
                    + rng.normal(0, 0.035)
                )

                rows.append(
                    {
                        "sample_id": sample_id,
                        "time_min": time_min,
                        "condition": condition,
                        "replicate": replicate,
                        "mask_path": f"masks/{filename}",
                        "marker_intensity": marker_intensity,
                    }
                )

    pd.DataFrame(rows).to_csv(output_dir / "manifest.csv", index=False)
