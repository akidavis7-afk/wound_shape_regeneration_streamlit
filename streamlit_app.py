from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if SRC_DIR.exists():
    sys.path.insert(0, str(SRC_DIR))

from io import BytesIO
from pathlib import Path
import shutil
import tempfile
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from wound_shape_regen.core import AnalysisConfig
from wound_shape_regen.demo import generate_demo_dataset
from wound_shape_regen.pipeline import analyze_dataset


BASE_DIR = Path(__file__).resolve().parent
DEMO_DIR = BASE_DIR / "data" / "demo"


def ensure_demo() -> None:
    if not (DEMO_DIR / "manifest.csv").exists():
        generate_demo_dataset(DEMO_DIR)


def safe_extract_zip(uploaded_bytes: bytes, target_dir: Path) -> Path:
    archive_path = target_dir / "upload.zip"
    archive_path.write_bytes(uploaded_bytes)

    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            resolved = (target_dir / member.filename).resolve()
            if target_dir.resolve() not in resolved.parents and resolved != target_dir.resolve():
                raise ValueError("ZIP contains an unsafe path.")
        archive.extractall(target_dir)

    manifests = list(target_dir.rglob("manifest.csv"))
    if len(manifests) != 1:
        raise ValueError(
            "The ZIP must contain exactly one manifest.csv and its mask files."
        )
    return manifests[0]


def load_dataset(
    use_demo: bool,
    uploaded_zip,
) -> tuple[pd.DataFrame, Path]:
    if use_demo:
        ensure_demo()
        return pd.read_csv(DEMO_DIR / "manifest.csv"), DEMO_DIR

    if uploaded_zip is None:
        raise ValueError("Upload a ZIP containing manifest.csv and mask images.")

    temp_dir = Path(tempfile.mkdtemp(prefix="wound_shape_upload_"))
    manifest_path = safe_extract_zip(uploaded_zip.getvalue(), temp_dir)
    st.session_state["uploaded_temp_dir"] = str(temp_dir)
    return pd.read_csv(manifest_path), manifest_path.parent


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def result_zip(results: dict[str, pd.DataFrame]) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "wound_shape_timeseries.csv",
            results["measured"].to_csv(index=False),
        )
        archive.writestr(
            "sample_regeneration_summary.csv",
            results["samples"].to_csv(index=False),
        )
        archive.writestr(
            "condition_summary.csv",
            results["conditions"].to_csv(index=False),
        )
        archive.writestr(
            "association_summary.csv",
            results["associations"].to_csv(index=False),
        )
    buffer.seek(0)
    return buffer.getvalue()


def trajectory_figure(
    measured: pd.DataFrame,
    value_column: str,
    ylabel: str,
    title: str,
):
    fig, ax = plt.subplots(figsize=(9, 5))
    for condition, condition_group in measured.groupby("condition", sort=True):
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
        ax.fill_between(x, mean - sem, mean + sem, alpha=0.2)

    ax.set_xlabel("Time after wounding (min)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def scatter_figure(samples: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    for condition, group in samples.groupby("condition", sort=True):
        ax.scatter(
            group["max_deformation_change"],
            group["marker_onset_min"],
            label=condition,
            s=60,
            alpha=0.8,
        )
    ax.set_xlabel("Maximum deformation change")
    ax.set_ylabel("Marker onset (min)")
    ax.set_title("Deformation versus regeneration-marker onset")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def mask_gallery(measured: pd.DataFrame) -> None:
    sample_options = sorted(measured["sample_id"].unique())
    selected_sample = st.selectbox("Sample", sample_options)
    sample = measured.loc[measured["sample_id"] == selected_sample].sort_values(
        "time_min"
    )

    selected_indices = np.linspace(
        0,
        len(sample) - 1,
        min(6, len(sample)),
        dtype=int,
    )
    columns = st.columns(len(selected_indices))
    for column, index in zip(columns, selected_indices):
        row = sample.iloc[index]
        image = Image.open(row["resolved_mask_path"]).convert("L")
        column.image(image, caption=f"{row['time_min']:.0f} min")


st.set_page_config(
    page_title="Wound-shape regeneration companion",
    page_icon="🧫",
    layout="wide",
)

st.title("🧫 Wound-shape regeneration companion")
st.caption(
    "Interactive wound-mask geometry, deformation, closure, and "
    "regeneration-onset analysis."
)
st.info(
    "The bundled data are synthetic. This is a topic-aligned engineering "
    "prototype, not a reproduction of a published experiment."
)

with st.sidebar:
    st.header("Analysis settings")
    pixel_size_um = st.number_input(
        "Pixel size (µm/pixel)",
        min_value=0.01,
        max_value=100.0,
        value=1.0,
        step=0.1,
    )
    marker_baseline_points = st.number_input(
        "Marker baseline points",
        min_value=2,
        max_value=10,
        value=3,
        step=1,
    )
    marker_onset_z = st.slider(
        "Marker-onset threshold (baseline SD)",
        1.0,
        8.0,
        3.0,
        0.5,
    )
    minimum_object_area_px = st.number_input(
        "Minimum object area (pixels)",
        min_value=5,
        max_value=10000,
        value=50,
        step=5,
    )

data_tab, run_tab, results_tab, about_tab = st.tabs(
    ["1. Data", "2. Run", "3. Results", "About"]
)

with data_tab:
    source = st.radio(
        "Choose a data source",
        ["Bundled synthetic demonstration", "Upload dataset ZIP"],
        horizontal=True,
    )
    use_demo = source == "Bundled synthetic demonstration"
    uploaded_zip = None

    if use_demo:
        ensure_demo()
        manifest_preview = pd.read_csv(DEMO_DIR / "manifest.csv")
        st.success("Synthetic demonstration data are ready.")
        st.dataframe(
            manifest_preview.head(30),
            width="stretch",
            hide_index=True,
        )
    else:
        uploaded_zip = st.file_uploader(
            "Upload ZIP containing manifest.csv and masks/",
            type="zip",
        )
        st.code(
            "dataset.zip\n"
            "└── dataset/\n"
            "    ├── manifest.csv\n"
            "    └── masks/\n"
            "        ├── sample01_t000.png\n"
            "        └── ...",
            language="text",
        )

with run_tab:
    if st.button("Run wound-shape analysis", type="primary", width="stretch"):
        try:
            manifest, dataset_dir = load_dataset(use_demo, uploaded_zip)
            config = AnalysisConfig(
                pixel_size_um=float(pixel_size_um),
                marker_baseline_points=int(marker_baseline_points),
                marker_onset_z=float(marker_onset_z),
                minimum_object_area_px=int(minimum_object_area_px),
            )
            st.session_state["wound_results"] = analyze_dataset(
                manifest,
                dataset_dir,
                config,
            )
            st.success("Analysis completed.")
        except Exception as exc:
            st.error(str(exc))

    if "wound_results" in st.session_state:
        results = st.session_state["wound_results"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Samples", results["samples"]["sample_id"].nunique())
        c2.metric("Masks", len(results["measured"]))
        c3.metric(
            "Conditions",
            results["samples"]["condition"].nunique(),
        )
        c4.metric(
            "Median marker onset",
            f"{results['samples']['marker_onset_min'].median():.1f} min",
        )

        st.subheader("Mask gallery")
        mask_gallery(results["measured"])

with results_tab:
    if "wound_results" not in st.session_state:
        st.warning("Run the analysis first.")
    else:
        results = st.session_state["wound_results"]

        fig = trajectory_figure(
            results["measured"],
            "normalized_area",
            "Normalized wound area",
            "Wound closure trajectories",
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        fig = trajectory_figure(
            results["measured"],
            "deformation_change",
            "Change in deformation index",
            "Wound-shape deformation trajectories",
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        if "marker_intensity" in results["measured"].columns:
            fig = trajectory_figure(
                results["measured"],
                "marker_intensity",
                "Marker intensity",
                "Regeneration-marker trajectories",
            )
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            fig = scatter_figure(results["samples"])
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        st.subheader("Sample summaries")
        st.dataframe(
            results["samples"],
            width="stretch",
            hide_index=True,
        )

        left, right = st.columns(2)
        with left:
            st.subheader("Condition summary")
            st.dataframe(
                results["conditions"],
                width="stretch",
                hide_index=True,
            )
        with right:
            st.subheader("Association summary")
            st.dataframe(
                results["associations"],
                width="stretch",
                hide_index=True,
            )

        st.download_button(
            "Download result tables as ZIP",
            data=result_zip(results),
            file_name="wound_shape_regeneration_results.zip",
            mime="application/zip",
            width="stretch",
        )

with about_tab:
    st.markdown(
        """
### Intended workflow

1. Segment the wound region in each time-lapse frame.
2. Export each binary mask as a PNG.
3. Record sample, time, condition, replicate, and relative image path in
   `manifest.csv`.
4. Optionally add a fluorescence or reporter `marker_intensity`.
5. Run the app and review geometry, closure, deformation, and onset summaries.

### Required manifest columns

`sample_id,time_min,condition,replicate,mask_path`

### Limitation

The deformation index is a shape descriptor. It does not directly measure
stress, force, tissue tension, or material properties.
"""
    )
