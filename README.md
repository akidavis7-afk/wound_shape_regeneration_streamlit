# Wound-shape regeneration companion

A reproducible Python workflow for converting binary wound masks into
time-resolved geometry, deformation, closure, and regeneration-marker summaries.

[Click here to view the Live Interactive Web App Demo]( https://woundshaperegenerationapp-9nwwxbr8izub8vdcm98d7c.streamlit.app)

## Project rationale

The motivating KAKENHI topic concerns how mechanical deformation of wound
shape triggers regeneration. A likely recurring dry-lab task is converting
time-lapse wound images into consistent quantitative trajectories and linking
shape changes to regeneration onset.

This repository is a **topic-aligned engineering demonstration**. It is not a
reproduction of a publication, and all bundled images are synthetic.

## What the workflow measures

- wound area and perimeter;
- centroid and equivalent radius;
- major/minor axes and aspect ratio;
- orientation and circularity;
- a transparent deformation index;
- normalized wound area and closure fraction;
- time of maximum deformation;
- interpolated 50% closure time;
- regeneration-marker onset;
- lag between peak deformation and marker onset;
- condition summaries and Spearman associations.

## Local Windows CMD test

```cmd
python -m pip install -r requirements.txt
python -m pip install -e .
python run.py demo --data-dir data\demo --config configs\demo.yaml --output-dir results\demo
python -m pytest -q
```

## Analyze your own masks

Prepare a folder containing `manifest.csv` and the mask images referenced by
the `mask_path` column:

```text
dataset/
├── manifest.csv
└── masks/
    ├── sample01_t000.png
    ├── sample01_t010.png
    └── ...
```

Required manifest columns:

```text
sample_id,time_min,condition,replicate,mask_path
```

Optional:

```text
marker_intensity
```

Run:

```cmd
python run.py analyze --manifest dataset\manifest.csv --config configs\demo.yaml --output-dir results\analysis
```

## Docker

```cmd
docker build -t wound-shape-regeneration .
docker run --rm -v "%cd%\results:/app/results" wound-shape-regeneration
```

## Outputs

```text
results/demo/
├── wound_shape_timeseries.csv
├── sample_regeneration_summary.csv
├── condition_summary.csv
├── association_summary.csv
├── wound_closure_trajectories.png
├── deformation_trajectories.png
├── marker_trajectories.png
├── deformation_vs_marker_onset.png
├── representative_masks.png
└── report.md
```

## Scientific limitations

The deformation index describes image geometry; it does not directly measure
force, stress, or tissue material properties. Binary-mask quality, image
calibration, biological replicates, marker kinetics, and the laboratory's
statistical plan remain essential.


## Streamlit app

Run locally:

```cmd
python run.py generate-demo --output-dir data\demo
python -m streamlit run streamlit_app.py
```

Open:

```text
http://localhost:8501
```

Docker:

```cmd
docker build -t wound-shape-regeneration-app .
docker run --rm -p 8501:8501 wound-shape-regeneration-app
```

The app supports the bundled synthetic demonstration or a ZIP containing one
`manifest.csv` and its binary PNG masks.
