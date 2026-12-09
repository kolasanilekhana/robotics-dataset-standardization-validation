"""End-to-end harmonization, validation, reporting and immutable snapshot creation."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import platform
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .validate import validate_and_measure, independent_snapshot_check


def _write_plot(report: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = report["display_name"].tolist()
    fps = pd.to_numeric(report["observed_fps"], errors="coerce").fillna(0).tolist()
    ax.bar(names, fps)
    ax.set_title("Observed sampling rate by dataset")
    ax.set_ylabel("Frames per second (Hz)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run_pipeline(data: pd.DataFrame, config: dict, output_dir: Path, provenance: dict | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    unified, metrics, report = validate_and_measure(data, config)
    unified = unified.sort_values(["dataset", "episode_index", "frame_index"], kind="stable").reset_index(drop=True)
    try:
        import pyarrow  # noqa: F401
        unified_path = output_dir / "unified_dataset.parquet"
        unified.to_parquet(unified_path, index=False)
    except ImportError:
        # CSV fallback keeps the demo runnable in minimal/offline Python environments.
        unified_path = output_dir / "unified_dataset.csv"
        unified.to_csv(unified_path, index=False)
    report.to_csv(output_dir / "quality_report.csv", index=False)
    (output_dir / "quality_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _write_plot(report, output_dir / "sampling_rate.png")

    digest = sha256(unified_path.read_bytes()).hexdigest()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snapshot_id = f"snapshot-{timestamp}-{digest[:8]}"
    snapshot_dir = output_dir / "snapshots" / snapshot_id
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    snapshot_table = snapshot_dir / unified_path.name
    snapshot_table.write_bytes(unified_path.read_bytes())
    manifest = {
        "snapshot_id": snapshot_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": "1.0.0",
        "row_count": int(len(unified)),
        "dataset_names": sorted(unified["dataset"].unique().tolist()),
        "sha256": digest,
        "table_file": snapshot_table.name,
        "table_format": snapshot_table.suffix.lstrip("."),
        "overall_quality_status": metrics["overall_status"],
        "provenance": provenance or {},
        "runtime": {"python": platform.python_version(), "pandas": pd.__version__},
    }
    (snapshot_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    snapshot_check = independent_snapshot_check(snapshot_dir)
    (snapshot_dir / "snapshot_validation.json").write_text(json.dumps(snapshot_check, indent=2), encoding="utf-8")
    (output_dir / "latest_snapshot.txt").write_text(snapshot_id + "\n", encoding="utf-8")
    return {"metrics": metrics, "snapshot": snapshot_check, "snapshot_dir": str(snapshot_dir),
            "output_dir": str(output_dir)}
