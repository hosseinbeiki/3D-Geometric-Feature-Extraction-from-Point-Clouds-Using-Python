# 3D Geometric Feature Extraction from Point Clouds Using Python

A modular Python pipeline for processing LiDAR point clouds — from raw input through
voxel downsampling, statistical outlier removal, normal estimation, RANSAC plane
detection, and extraction of local geometric features (planarity, roughness, surface
variation, and nearest-neighbor distance).

The pipeline is designed to be **experiment-friendly**: every stage logs its results
to CSV, saves diagnostic plots, and caches intermediate outputs so parameter sweeps
can be re-run without recomputing everything.

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Stages](#pipeline-stages)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Outputs](#outputs)
- [Configuration](#configuration)
- [Caching](#caching)
- [Data](#data)
- [License](#license)

---

## Overview

Point clouds acquired from LiDAR or depth sensors are noisy, unevenly sampled, and
lack the structured grid of images. This project builds a reproducible pipeline that:

1. Loads a raw point cloud (`data/raw/lidar.ply`).
2. Downsamples it at multiple voxel resolutions and compares the trade-offs.
3. Removes statistical outliers using several SOR parameter settings.
4. Estimates surface normals.
5. Detects dominant planar structures with RANSAC and studies threshold sensitivity.
6. Computes per-point geometric features at multiple neighborhood radii.
7. Produces a final annotated cloud and summary report.

All stages are logged and visualized, making the repo useful both as a working tool
and as a reference for the underlying geometric algorithms.

---

## Pipeline Stages

| # | Stage | Description | Output folder |
|---|-------|-------------|---------------|
| 1 | **Data loading** | Read the raw `.ply` cloud, report point count, bounding box, and sampling statistics. | `results/01_data/` |
| 2 | **Voxel downsampling** | Downsample at 5 voxel sizes (`V1`–`V5`) and compare density vs. fidelity. | `results/02_voxel/` |
| 3 | **Statistical Outlier Removal** | Apply SOR with 3 parameter sets (`S1`–`S3`) on each voxel cloud (`V1`–`V5`). | `results/03_sor/` |
| 4 | **Normal estimation** | Estimate per-point normals and evaluate quality/orientation. | `results/04_normals/` |
| 5 | **RANSAC plane detection** | Detect dominant planes and sweep thresholds to study sensitivity. | `results/05_ransac/` |
| 6 | **Geometric features** | Compute planarity, roughness, surface variation, and NN distance at several radii. | `results/06_features/` |
| 7 | **Final pipeline** | Combine the best configuration into the final annotated cloud and summary. | `results/07_final/` |

Each stage writes its own CSV results, PNG diagnostics, and (where applicable) `.ply`
clouds.

---

## Project Structure

```
.
├── data/
│   └── raw/
│       ├── .keep
│       └── lidar.ply              # raw input point cloud (not tracked in full — see data/Raw_Data_Link.txt)
├── notebooks/
│   └── Pipeline.ipynb             # interactive walkthrough of the full pipeline
├── src/
│   ├── common.py                  # shared utilities (I/O, plotting, distance helpers)
│   ├── config.py                  # central configuration (paths, radii, thresholds, seeds)
│   ├── steps.py                   # implementation of individual pipeline stages
│   ├── experiments.py             # parameter sweeps (voxel, SOR, RANSAC, radii)
│   ├── final.py                   # runs the best configuration end-to-end
│   └── main.py                    # CLI entry point
├── results/
│   ├── 01_data/                   # stage 1 outputs
│   ├── 02_voxel/                  # stage 2 outputs
│   ├── 03_sor/                    # stage 3 outputs
│   ├── 04_normals/                # stage 4 outputs
│   ├── 05_ransac/                 # stage 5 outputs
│   ├── 06_features/               # stage 6 outputs
│   ├── 07_final/                  # stage 7 outputs
│   ├── _cache/                    # cached intermediate pickles (keyed by config hash)
│   └── experiments.xlsx           # consolidated experiment log
├── requirements.txt
└── README.md
```

---

## Requirements

- Python 3.10+  <!-- TODO: confirm exact version you used -->
- The packages listed in `requirements.txt` — typically:
  - `numpy`, `scipy`, `pandas`
  - `open3d`  <!-- or whatever library you use for point-cloud I/O and neighbors -->
  - `scikit-learn`
  - `matplotlib`, `seaborn`
  - `openpyxl` (for `experiments.xlsx`)
  - `tqdm`

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/hosseinbeiki/3D-Geometric-Feature-Extraction-from-Point-Clouds-Using-Python.git
cd 3D-Geometric-Feature-Extraction-from-Point-Clouds-Using-Python

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

Place your raw cloud at `data/raw/lidar.ply` (see [Data](#data)), then run:

```bash
# Run the full pipeline with default configuration
python -m src.main

# Run a specific stage (if supported by main.py — check --help)
python -m src.main --stage voxel
python -m src.main --stage sor
python -m src.main --stage ransac
python -m src.main --stage features
```

You can also explore the pipeline interactively:

```bash
jupyter notebook notebooks/Pipeline.ipynb
```

All parameters (voxel sizes, SOR thresholds, RANSAC distances, feature radii,
random seeds) live in `src/config.py`. See [Configuration](#configuration).

---

## Outputs

Every run populates `results/` with the following artifacts:

### `01_data/`
- `input_cloud.ply` — loaded raw cloud
- `data_info.csv` — point count, bbox, spacing
- `raw.png` — quick visualization

### `02_voxel/`
- `V1.ply` … `V5.ply` — downsampled clouds at each voxel size
- `voxel_results.csv` — point count, density, runtime per voxel size
- `voxel_comparison.png`, `voxel_plots.png`

### `03_sor/`
- `V{i}-S{j}_clean.ply` / `V{i}-S{j}_removed.ply` — cleaned cloud and rejected points
  for each voxel size `i` and SOR setting `j`
- `sor_results.csv` — inlier/outlier counts and statistics
- `sor_before_after.png`, `sor_plot.png`

### `04_normals/`
- `normal_results.csv` — normal estimation stats
- `normals_comparison.png`, `normal_plots.png`

### `05_ransac/`
- `ransac_runs.csv` — per-run plane fits
- `ransac_summary.csv` — aggregated results
- `threshold_comparison.png`, `threshold_sensitivity.png`, `top_candidates.png`

### `06_features/`
- `feature_results.csv` — per-radius feature statistics
- `feature_plots.png`
- `planarity_radius_comparison.png`, `roughness_radius_comparison.png`,
  `surface_variation_radius_comparison.png`

### `07_final/`
- `final_cloud_with_normals.ply` — final annotated cloud
- `voxel.ply`, `removed.ply`, `plane_inliers.ply`, `plane_outliers.ply`,
  `plane_colored.ply` — intermediate and diagnostic clouds
- `featuremap_{planarity,roughness,surface_variation,nn_distance}.ply` — scalar
  fields written to the cloud
- `featuremap_{planarity,roughness,surface_variation,nn_distance}.png` — heatmaps
- `feature_table.csv` — per-point feature table
- `final_run.csv`, `radius_check.csv` — run metadata and radius validation
- `pipeline_summary.png` — overview of the final pipeline

---

## Configuration

All tunable parameters are centralized in `src/config.py`:

- **Voxel sizes** for `V1`–`V5`  <!-- TODO: list actual values, e.g. 0.05, 0.10, ... -->
- **SOR settings** `S1`–`S3` (neighbor count `k` and std-dev multiplier)
- **Normal estimation** neighborhood radius / kNN
- **RANSAC** distance threshold, iterations, minimum inlier count, threshold sweep range
- **Feature radii** for planarity / roughness / surface variation
- **Random seed** for reproducibility

Edit `config.py` to change defaults, or override per-run via CLI flags (if supported).

---

## Caching

Intermediate results are cached under `results/_cache/<hash>/` as `.pkl` files,
keyed by a hash of the relevant configuration. This means:

- Re-running a stage with unchanged config is instant.
- Changing a parameter only recomputes the affected stages.
- Delete a hash folder to force a full recomputation of that configuration.

---

## Data

The raw cloud used for development is not always tracked in full in Git (see
`data/Raw_Data_Link.txt` for the download link). Place the file at:

```
data/raw/lidar.ply
```

before running the pipeline. The `.ply` files under `results/` are likewise
generated outputs; they are included here so the repository is self-contained for
inspection, but can be regenerated from the raw data with `python -m src.main`.

<!-- TODO: add a short description of the dataset (source, size, units, sensor). -->

---

## License

<!-- TODO: choose a license, e.g. MIT. If you don't want to add one, delete this section. -->
This project is released under the MIT License. See `LICENSE` for details.
