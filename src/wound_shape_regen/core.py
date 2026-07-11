from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr


REQUIRED_MANIFEST_COLUMNS = {
    "sample_id",
    "time_min",
    "condition",
    "replicate",
    "mask_path",
}


@dataclass(frozen=True)
class AnalysisConfig:
    pixel_size_um: float = 1.0
    marker_baseline_points: int = 3
    marker_onset_z: float = 3.0
    minimum_object_area_px: int = 50


def validate_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_MANIFEST_COLUMNS.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if manifest.empty:
        raise ValueError("Manifest is empty.")

    clean = manifest.copy()
    clean["sample_id"] = clean["sample_id"].astype(str)
    clean["condition"] = clean["condition"].astype(str)
    clean["replicate"] = clean["replicate"].astype(str)
    clean["mask_path"] = clean["mask_path"].astype(str)
    clean["time_min"] = pd.to_numeric(clean["time_min"], errors="raise")

    if clean[["sample_id", "time_min"]].duplicated().any():
        duplicated = clean.loc[
            clean[["sample_id", "time_min"]].duplicated(),
            ["sample_id", "time_min"],
        ]
        raise ValueError(
            "Duplicate sample/time rows found: "
            + duplicated.astype(str).agg("@".join, axis=1).str.cat(sep=", ")
        )

    if "marker_intensity" in clean.columns:
        clean["marker_intensity"] = pd.to_numeric(
            clean["marker_intensity"], errors="coerce"
        )

    return clean.sort_values(["sample_id", "time_min"]).reset_index(drop=True)


def load_binary_mask(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Mask file not found: {path}")
    image = Image.open(path).convert("L")
    array = np.asarray(image, dtype=np.uint8)
    mask = array > 0
    if mask.ndim != 2:
        raise ValueError(f"Mask must be 2D: {path}")
    return mask


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
    largest_label = int(np.argmax(sizes)) + 1
    return labels == largest_label


def measure_mask(
    mask: np.ndarray,
    pixel_size_um: float,
    minimum_object_area_px: int,
) -> dict[str, float]:
    mask = _largest_component(mask)
    area_px = int(mask.sum())
    if area_px < minimum_object_area_px:
        raise ValueError(
            f"Largest object has only {area_px} pixels; "
            f"minimum is {minimum_object_area_px}."
        )

    eroded = ndimage.binary_erosion(mask)
    boundary = mask & ~eroded
    perimeter_px = int(boundary.sum())

    coordinates = np.argwhere(mask)
    y = coordinates[:, 0].astype(float)
    x = coordinates[:, 1].astype(float)
    centroid_y = float(y.mean())
    centroid_x = float(x.mean())

    centered = np.column_stack([x - centroid_x, y - centroid_y])
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 1e-12)
    principal_vector = eigenvectors[:, order[0]]

    major_axis_px = 4.0 * float(np.sqrt(eigenvalues[0]))
    minor_axis_px = 4.0 * float(np.sqrt(eigenvalues[1]))
    aspect_ratio = major_axis_px / minor_axis_px
    orientation_deg = float(
        np.degrees(np.arctan2(principal_vector[1], principal_vector[0]))
    )

    circularity = (
        4.0 * np.pi * area_px / (perimeter_px**2)
        if perimeter_px > 0
        else np.nan
    )
    circularity = float(np.clip(circularity, 0.0, 1.0))
    equivalent_radius_px = float(np.sqrt(area_px / np.pi))

    # A dimensionless shape-deformation score:
    # 0 for an ideal circle; larger values for elongated/irregular wounds.
    deformation_index = float(
        np.sqrt((np.log(aspect_ratio) ** 2) + ((1.0 - circularity) ** 2))
    )

    return {
        "area_px": area_px,
        "area_um2": area_px * pixel_size_um**2,
        "perimeter_px": perimeter_px,
        "perimeter_um": perimeter_px * pixel_size_um,
        "centroid_x_px": centroid_x,
        "centroid_y_px": centroid_y,
        "major_axis_px": major_axis_px,
        "minor_axis_px": minor_axis_px,
        "aspect_ratio": aspect_ratio,
        "orientation_deg": orientation_deg,
        "circularity": circularity,
        "equivalent_radius_px": equivalent_radius_px,
        "deformation_index": deformation_index,
    }


def measure_manifest(
    manifest: pd.DataFrame,
    base_dir: Path,
    config: AnalysisConfig,
) -> pd.DataFrame:
    clean = validate_manifest(manifest)
    records: list[dict[str, object]] = []

    for _, row in clean.iterrows():
        mask_path = Path(row["mask_path"])
        if not mask_path.is_absolute():
            mask_path = base_dir / mask_path

        metrics = measure_mask(
            load_binary_mask(mask_path),
            pixel_size_um=config.pixel_size_um,
            minimum_object_area_px=config.minimum_object_area_px,
        )
        record = row.to_dict()
        record["resolved_mask_path"] = str(mask_path)
        record.update(metrics)
        records.append(record)

    measured = pd.DataFrame(records)
    return add_normalized_trajectories(measured)


def add_normalized_trajectories(measured: pd.DataFrame) -> pd.DataFrame:
    result_parts: list[pd.DataFrame] = []

    for sample_id, group in measured.groupby("sample_id", sort=True):
        group = group.sort_values("time_min").copy()
        initial_area = float(group["area_um2"].iloc[0])
        initial_deformation = float(group["deformation_index"].iloc[0])

        if initial_area <= 0:
            raise ValueError(f"Initial area is zero for sample {sample_id}")

        group["normalized_area"] = group["area_um2"] / initial_area
        group["closure_fraction"] = 1.0 - group["normalized_area"]
        group["deformation_change"] = (
            group["deformation_index"] - initial_deformation
        )
        result_parts.append(group)

    return pd.concat(result_parts, ignore_index=True)


def _interpolate_crossing(
    time_values: np.ndarray,
    values: np.ndarray,
    threshold: float,
    direction: str,
) -> float:
    for index in range(1, len(values)):
        previous = values[index - 1]
        current = values[index]
        crossed = (
            previous < threshold <= current
            if direction == "up"
            else previous > threshold >= current
        )
        if not crossed:
            continue
        value_delta = current - previous
        if value_delta == 0:
            return float(time_values[index])
        fraction = (threshold - previous) / value_delta
        return float(
            time_values[index - 1]
            + fraction * (time_values[index] - time_values[index - 1])
        )
    return np.nan


def marker_onset_time(
    time_values: np.ndarray,
    marker_values: np.ndarray,
    baseline_points: int,
    onset_z: float,
) -> tuple[float, float]:
    finite = np.isfinite(marker_values)
    time_values = time_values[finite]
    marker_values = marker_values[finite]
    if len(marker_values) < baseline_points + 2:
        return np.nan, np.nan

    baseline = marker_values[:baseline_points]
    baseline_mean = float(np.mean(baseline))
    baseline_sd = float(np.std(baseline, ddof=1)) if baseline_points > 1 else 0.0
    robust_floor = max(0.05 * max(abs(baseline_mean), 1.0), 1e-6)
    threshold = baseline_mean + onset_z * max(baseline_sd, robust_floor)

    onset = _interpolate_crossing(
        time_values,
        marker_values,
        threshold,
        direction="up",
    )
    return onset, threshold


def summarize_samples(
    measured: pd.DataFrame,
    config: AnalysisConfig,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []

    for sample_id, group in measured.groupby("sample_id", sort=True):
        group = group.sort_values("time_min")
        time_values = group["time_min"].to_numpy(dtype=float)

        peak_index = group["deformation_change"].idxmax()
        peak_row = group.loc[peak_index]

        t50 = _interpolate_crossing(
            time_values,
            group["closure_fraction"].to_numpy(dtype=float),
            0.5,
            direction="up",
        )

        marker_onset = np.nan
        marker_threshold = np.nan
        if "marker_intensity" in group.columns:
            marker_onset, marker_threshold = marker_onset_time(
                time_values,
                group["marker_intensity"].to_numpy(dtype=float),
                config.marker_baseline_points,
                config.marker_onset_z,
            )

        records.append(
            {
                "sample_id": sample_id,
                "condition": group["condition"].iloc[0],
                "replicate": group["replicate"].iloc[0],
                "initial_area_um2": float(group["area_um2"].iloc[0]),
                "final_area_um2": float(group["area_um2"].iloc[-1]),
                "final_closure_fraction": float(
                    group["closure_fraction"].iloc[-1]
                ),
                "max_deformation_change": float(
                    group["deformation_change"].max()
                ),
                "peak_deformation_time_min": float(peak_row["time_min"]),
                "peak_aspect_ratio": float(peak_row["aspect_ratio"]),
                "minimum_circularity": float(group["circularity"].min()),
                "t50_closure_min": t50,
                "marker_onset_min": marker_onset,
                "marker_threshold": marker_threshold,
                "deformation_to_marker_lag_min": (
                    marker_onset - float(peak_row["time_min"])
                    if np.isfinite(marker_onset)
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(records)


def condition_summary(sample_summary: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = [
        "final_closure_fraction",
        "max_deformation_change",
        "peak_deformation_time_min",
        "t50_closure_min",
        "marker_onset_min",
        "deformation_to_marker_lag_min",
    ]

    records: list[dict[str, object]] = []
    for condition, group in sample_summary.groupby("condition", sort=True):
        record: dict[str, object] = {
            "condition": condition,
            "samples": len(group),
        }
        for column in numeric_columns:
            values = pd.to_numeric(group[column], errors="coerce")
            record[f"{column}_mean"] = float(values.mean())
            record[f"{column}_sem"] = float(values.sem())
        records.append(record)
    return pd.DataFrame(records)


def association_summary(sample_summary: pd.DataFrame) -> pd.DataFrame:
    comparisons = [
        (
            "max_deformation_change",
            "marker_onset_min",
            "deformation_vs_marker_onset",
        ),
        (
            "max_deformation_change",
            "t50_closure_min",
            "deformation_vs_t50_closure",
        ),
        (
            "peak_aspect_ratio",
            "marker_onset_min",
            "aspect_ratio_vs_marker_onset",
        ),
    ]
    records = []

    for x_column, y_column, label in comparisons:
        subset = sample_summary[[x_column, y_column]].dropna()
        if len(subset) < 3:
            rho = np.nan
            p_value = np.nan
        else:
            rho, p_value = spearmanr(
                subset[x_column].to_numpy(dtype=float),
                subset[y_column].to_numpy(dtype=float),
            )
        records.append(
            {
                "comparison": label,
                "x": x_column,
                "y": y_column,
                "n": len(subset),
                "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                "p_value": float(p_value)
                if np.isfinite(p_value)
                else np.nan,
            }
        )
    return pd.DataFrame(records)
