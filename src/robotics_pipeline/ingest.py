"""Readers for CSV/Parquet exports and local LeRobot v2/v3-style directories."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


def _json_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return json.dumps(value, separators=(",", ":"))
    if pd.isna(value):
        return "[]"
    return json.dumps(value, separators=(",", ":"))


def _find_column(columns: list[str], candidates: list[str]) -> str | None:
    lower = {str(c).lower(): str(c) for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def standardize_frame(frame: pd.DataFrame, dataset_name: str, metadata: dict | None = None) -> pd.DataFrame:
    """Map common LeRobot/export column names into the pipeline's stable schema."""
    metadata = metadata or {}
    cols = list(frame.columns)
    timestamp_col = _find_column(cols, ["timestamp", "timestamp_s", "time_s", "time"])
    episode_col = _find_column(cols, ["episode_index", "episode", "episode_id"])
    frame_col = _find_column(cols, ["frame_index", "frame", "index"])
    state_col = _find_column(cols, ["observation.state", "observation_state", "state", "observation"])
    action_col = _find_column(cols, ["action", "actions", "command"])
    task_col = _find_column(cols, ["task", "task_index", "language_instruction"])

    out = pd.DataFrame(index=frame.index)
    out["dataset"] = dataset_name
    out["episode_index"] = frame[episode_col] if episode_col else 0
    out["frame_index"] = frame[frame_col] if frame_col else frame.groupby(out["episode_index"]).cumcount()
    out["timestamp_s"] = pd.to_numeric(frame[timestamp_col], errors="coerce") if timestamp_col else np.nan
    out["state_json"] = frame[state_col].map(_json_value) if state_col else "[]"
    out["action_json"] = frame[action_col].map(_json_value) if action_col else "[]"
    out["task"] = frame[task_col].astype(str) if task_col else "unspecified"
    out["coordinate_frame"] = metadata.get("coordinate_frame", "unspecified")
    out["position_unit"] = metadata.get("position_unit", "unspecified")
    out["angle_unit"] = metadata.get("angle_unit", "unspecified")
    out["source_format"] = metadata.get("source_format", "tabular_export")
    return out.reset_index(drop=True)


def read_dataset_folder(folder: Path, dataset_name: str, metadata: dict | None = None) -> pd.DataFrame:
    """Read all CSV/Parquet shards below a folder and harmonize them."""
    metadata = dict(metadata or {})
    info_path = folder / "meta" / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        metadata.setdefault("source_format", info.get("codebase_version", "lerobot"))
        # Do not infer physical units or frames from vector shape.
        metadata.setdefault("lerobot_fps", info.get("fps"))
    files = sorted(list(folder.rglob("*.parquet")) + list(folder.rglob("*.csv")))
    files = [p for p in files if "meta/episodes" not in p.as_posix() and p.name not in {"tasks.parquet"}]
    if not files:
        raise FileNotFoundError(f"No CSV or Parquet data shards found under {folder}")
    frames = []
    for path in files:
        raw = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        if raw.empty:
            continue
        frames.append(standardize_frame(raw, dataset_name, metadata))
    if not frames:
        raise ValueError(f"No non-empty data shards found under {folder}")
    return pd.concat(frames, ignore_index=True)


def read_input_root(input_root: Path, config: dict) -> pd.DataFrame:
    pieces = []
    for key, spec in config["datasets"].items():
        folder = input_root / key
        if not folder.exists():
            raise FileNotFoundError(f"Expected input folder missing: {folder}")
        pieces.append(read_dataset_folder(folder, key, spec))
    return pd.concat(pieces, ignore_index=True)
