from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def plot_trajectories(
    measured: pd.DataFrame,
    value_column: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    for condition, condition_group in measured.groupby("condition", sort=True):
        for _, sample_group in condition_group.groupby("sample_id", sort=True):
            sample_group = sample_group.sort_values("time_min")
            ax.plot(
                sample_group["time_min"],
                sample_group[value_column],
                alpha=0.18,
                linewidth=0.9,
            )

        summary = (
            condition_group.groupby("time_min", as_index=False)[value_column]
            .agg(["mean", "sem"])
            .reset_index()
            .sort_values("time_min")
        )
        x = summary["time_min"].to_numpy(dtype=float)
        mean = summary["mean"].to_numpy(dtype=float)
        sem = summary["sem"].fillna(0).to_numpy(dtype=float)
        ax.plot(x, mean, linewidth=2.4, label=condition)
        ax.fill_between(x, mean - sem, mean + sem, alpha=0.18)

    ax.set_xlabel("Time after wounding (min)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_deformation_onset(
    sample_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for condition, group in sample_summary.groupby("condition", sort=True):
        ax.scatter(
            group["max_deformation_change"],
            group["marker_onset_min"],
            label=condition,
            s=55,
            alpha=0.8,
        )
    ax.set_xlabel("Maximum deformation change")
    ax.set_ylabel("Marker onset (min)")
    ax.set_title("Wound deformation versus regeneration-marker onset")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_representative_masks(
    measured: pd.DataFrame,
    output_path: Path,
) -> None:
    conditions = sorted(measured["condition"].unique())
    selected_times = [0.0, 30.0, 60.0, 100.0]

    fig, axes = plt.subplots(
        len(conditions),
        len(selected_times),
        figsize=(11, 5.5),
        squeeze=False,
    )

    for row_index, condition in enumerate(conditions):
        sample_id = (
            measured.loc[measured["condition"] == condition, "sample_id"]
            .sort_values()
            .iloc[0]
        )
        sample = measured.loc[measured["sample_id"] == sample_id]
        for column_index, target_time in enumerate(selected_times):
            row = sample.iloc[
                (sample["time_min"] - target_time).abs().argsort().iloc[0]
            ]
            image = Image.open(row["resolved_mask_path"]).convert("L")
            axes[row_index, column_index].imshow(image, cmap="gray")
            axes[row_index, column_index].set_title(
                f"{condition}\n{row['time_min']:.0f} min"
            )
            axes[row_index, column_index].axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
