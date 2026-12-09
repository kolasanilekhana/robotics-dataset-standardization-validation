# Robotics Dataset Standardization and Validation Pipeline

A reproducible Python pipeline for harmonizing robotics time-series data, validating dataset quality, and creating hash-verified snapshots.

## Included results

The repository includes a ready-to-view `results/` directory containing:

- `unified_dataset.csv` — normalized output table.
- `quality_report.csv` and `quality_metrics.json` — validation metrics.
- `sampling_rate.png` — sampling-rate visualization.
- `run_summary.json` — run configuration and summary.
- `snapshots/` — versioned snapshots, manifests, and independent snapshot verification reports.


## What the pipeline does

- Reads tabular CSV/Parquet data and supported local LeRobot-style data folders.
- Harmonizes episode/frame indices, timestamps, state, action, task, coordinate-frame metadata, and units.
- Checks missing values, duplicate timestamps, non-positive time intervals, frame-index gaps, and observed sampling rates.
- Produces quality reports and a unified table.
- Creates a snapshot with a SHA-256 manifest and independently verifies its contents.

## Repository layout

```text
robotics_dataset_pipeline/
├── configs/datasets.json
├── data/demo/                 # deterministic test fixtures
├── results/                   # generated reports, plot, unified table, snapshots
├── scripts/                   # dataset download and execution helpers
├── src/robotics_pipeline/
├── tests/
├── pyproject.toml
├── RESULTS_PROVENANCE.md
└── README.md
```

## Quick start (Windows PowerShell)

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,hub]"
python -m robotics_pipeline.cli --demo
pytest -q
```

The included `results/` folder is already populated, so you can inspect it without running the demo again.

## Dataset sources and local processing

Configured Hugging Face dataset repositories:

- PushT: https://huggingface.co/datasets/lerobot/pusht
- ALOHA Sim transfer-cube human demonstrations: https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human

To download and process these datasets in an internet-connected environment (the generated reports and snapshots are written to `results/`):

```powershell
python scripts/download_datasets.py
python -m robotics_pipeline.cli --input-dir data/raw --output-dir results
```

The downloader excludes videos and retrieves metadata plus tabular Parquet shards. Dataset field semantics, units, and coordinate frames must be confirmed from source metadata; unknown values should remain unspecified rather than guessed. The reader does not decode video streams or flatten arbitrary nested image payloads.

## Tests

```powershell
pytest -q
```

Tests cover schema conversion, an end-to-end pipeline run, duplicate-timestamp detection, and snapshot tamper detection.

## Scope

This is a dataset engineering and validation project, not a robot controller or policy-training system. CSV/Parquet records are processed; camera videos are outside the unified table.
