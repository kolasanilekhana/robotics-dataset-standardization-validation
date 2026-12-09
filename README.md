# Robotics Dataset Standardization and Validation Pipeline

A reproducible Python pipeline for harmonizing robotics time-series data, validating dataset quality, and creating hash-verified snapshots.

## Included Results

The repository includes a ready-to-view `results/` directory containing:

- `unified_dataset.csv` — normalized output table.
- `quality_report.csv` and `quality_metrics.json` — dataset validation metrics.
- `sampling_rate.png` — sampling-rate visualization.
- `run_summary.json` — run configuration and summary.
- `snapshots/` — versioned snapshots, manifests, and independent snapshot verification reports.

## What the Pipeline Does

- Reads tabular CSV/Parquet data and supported local LeRobot-style data folders.
- Harmonizes episode/frame indices, timestamps, state, action, task, coordinate-frame metadata, and units.
- Checks missing values, duplicate timestamps, non-positive time intervals, frame-index gaps, and observed sampling rates.
- Generates quality reports and a unified dataset.
- Creates versioned snapshots with SHA-256 manifests and independently verifies their contents.

## Pipeline Architecture

The pipeline follows these stages:

```mermaid
flowchart TD
    A["Input Robotics Datasets<br/>CSV / Parquet / LeRobot-style data"]
    B["Data Ingestion<br/>Read and extract records"]
    C["Schema Standardization<br/>Align timestamps, states, actions,<br/>episode and frame indices"]
    D["Data Validation<br/>Check missing values, timestamps,<br/>frame gaps and sampling rates"]
    E["Quality Reports<br/>Generate metrics and visualizations"]
    F["Unified Dataset<br/>Export standardized records"]
    G["Snapshot Creation<br/>Generate versioned snapshot<br/>and SHA-256 manifest"]
    H["Independent Verification<br/>Verify snapshot integrity"]

    A --> B --> C --> D --> E
    D --> F
    F --> G --> H
```

Each stage performs a separate task, making the pipeline easier to maintain, test, and extend to additional robotics datasets.

## Repository Layout

```text
robotics_dataset_pipeline/
├── configs/
│   └── datasets.json
├── data/
│   └── demo/                  # Deterministic test fixtures
├── results/                   # Generated reports and snapshots
├── scripts/                   # Dataset download and execution helpers
├── src/
│   └── robotics_pipeline/
├── tests/
├── pyproject.toml
├── RESULTS_PROVENANCE.md
└── README.md
```

## Quick Start (Windows PowerShell)

### 1. Create and activate a virtual environment

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev,hub]"
```

### 3. Run the demo pipeline

```powershell
python -m robotics_pipeline.cli --demo
```

### 4. Run the tests

```powershell
pytest -q
```

The included `results/` folder is already populated, so you can inspect the generated outputs without running the demo again.

## Dataset Sources and Local Processing

Configured Hugging Face dataset repositories:

- **PushT:** https://huggingface.co/datasets/lerobot/pusht
- **ALOHA Sim Transfer Cube Human Demonstrations:** https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human

### Download and process datasets

Run the following commands in an internet-connected environment:

```powershell
python scripts/download_datasets.py
```

Then process the downloaded datasets:

```powershell
python -m robotics_pipeline.cli --input-dir data/raw --output-dir results
```

The downloader excludes videos and retrieves metadata plus tabular Parquet shards.

Dataset field semantics, units, and coordinate frames must be confirmed from source metadata. Unknown values should remain unspecified rather than guessed.

The reader does not decode video streams or flatten arbitrary nested image payloads.

## Tests

Run the test suite using:

```powershell
pytest -q
```

Tests cover:

- Schema conversion.
- End-to-end pipeline execution.
- Duplicate-timestamp detection.
- Snapshot tamper detection.

## Project Scope

This is a robotics dataset engineering and validation project, not a robot controller or policy-training system.

The pipeline processes CSV/Parquet records. Camera videos are outside the unified table.