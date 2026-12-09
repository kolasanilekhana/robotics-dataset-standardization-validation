"""Quality checks for time-series robotics data."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

REQUIRED = ["dataset", "episode_index", "frame_index", "timestamp_s", "state_json", "action_json",
            "coordinate_frame", "position_unit", "angle_unit"]


def validate_and_measure(data: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    missing_columns = [c for c in REQUIRED if c not in data.columns]
    if missing_columns:
        raise ValueError(f"Unified schema missing required columns: {missing_columns}")

    df = data.copy()
    df["timestamp_s"] = pd.to_numeric(df["timestamp_s"], errors="coerce")
    df["frame_index"] = pd.to_numeric(df["frame_index"], errors="coerce")
    df["episode_index"] = pd.to_numeric(df["episode_index"], errors="coerce")
    df["dt_s"] = df.groupby(["dataset", "episode_index"])["timestamp_s"].diff()
    df["sample_rate_hz"] = 1.0 / df["dt_s"].where(df["dt_s"] > 0)

    report_rows = []
    for name, group in df.groupby("dataset", sort=True):
        spec = config["datasets"].get(name, {})
        eps = group.groupby("episode_index", sort=True)
        dts = group["dt_s"].dropna()
        positive_dts = dts[dts > 0]
        observed_fps = float(1.0 / positive_dts.median()) if len(positive_dts) else None
        expected = spec.get("expected_fps")
        rate_error = (abs(observed_fps - expected) / expected * 100.0
                      if observed_fps is not None and expected else None)
        duplicate_timestamps = int(group.duplicated(["episode_index", "timestamp_s"]).sum())
        non_monotonic = 0
        for _, ep in eps:
            t = ep["timestamp_s"].to_numpy(dtype=float)
            non_monotonic += int(np.sum(np.diff(t[np.isfinite(t)]) <= 0))
        missing_ts = int(group["timestamp_s"].isna().sum())
        missing_state = int(group["state_json"].isin(["[]", "", "null"]).sum())
        missing_action = int(group["action_json"].isin(["[]", "", "null"]).sum())
        unknown_frames = int((group["coordinate_frame"] == "unspecified").sum())
        unknown_units = int(((group["position_unit"] == "unspecified") |
                             (group["angle_unit"] == "unspecified")).sum())
        frame_gaps = 0
        for _, ep in eps:
            idx = ep["frame_index"].dropna().to_numpy(dtype=float)
            if len(idx) > 1:
                frame_gaps += int(np.sum(np.diff(idx) != 1))
        checks = {
            "timestamp_missing_rows": missing_ts,
            "non_monotonic_or_nonpositive_intervals": non_monotonic,
            "duplicate_timestamps": duplicate_timestamps,
            "frame_index_gaps": frame_gaps,
            "missing_state_rows": missing_state,
            "missing_action_rows": missing_action,
            "unspecified_coordinate_frame_rows": unknown_frames,
            "unspecified_unit_rows": unknown_units,
        }
        hard_fail = missing_ts + non_monotonic + duplicate_timestamps + missing_state + missing_action
        warnings = frame_gaps + unknown_frames + unknown_units
        status = "PASS" if hard_fail == 0 else "FAIL"
        report_rows.append({
            "dataset": name,
            "display_name": spec.get("display_name", name),
            "rows": int(len(group)),
            "episodes": int(group["episode_index"].nunique()),
            "observed_fps": round(observed_fps, 4) if observed_fps is not None else None,
            "expected_fps_config": expected,
            "sampling_rate_error_pct": round(rate_error, 2) if rate_error is not None else None,
            "timestamp_coverage_pct": round(100 * (1 - missing_ts / max(len(group), 1)), 2),
            "state_coverage_pct": round(100 * (1 - missing_state / max(len(group), 1)), 2),
            "action_coverage_pct": round(100 * (1 - missing_action / max(len(group), 1)), 2),
            "hard_errors": hard_fail,
            "warnings": warnings,
            "status": status,
            **checks,
        })
    metrics = {"overall_status": "PASS" if all(r["status"] == "PASS" for r in report_rows) else "FAIL",
               "datasets": report_rows,
               "validation_policy": "Missing timestamps/state/actions, duplicate timestamps and non-positive time intervals fail. Unspecified units/frames and frame-index gaps warn; they are not silently guessed."}
    return df, metrics, pd.DataFrame(report_rows)


def independent_snapshot_check(snapshot_dir) -> dict:
    """Re-read the released table and verify row counts and manifest hashes."""
    from hashlib import sha256
    from pathlib import Path
    root = Path(snapshot_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    table = root / manifest["table_file"]
    actual_hash = sha256(table.read_bytes()).hexdigest()
    loaded = pd.read_parquet(table) if table.suffix == ".parquet" else pd.read_csv(table)
    return {
        "snapshot_id": manifest["snapshot_id"],
        "hash_matches": actual_hash == manifest["sha256"],
        "row_count_matches": len(loaded) == manifest["row_count"],
        "actual_rows": int(len(loaded)),
        "manifest_rows": int(manifest["row_count"]),
        "independent_validation": "PASS" if actual_hash == manifest["sha256"] and len(loaded) == manifest["row_count"] else "FAIL",
    }
