import json
from pathlib import Path
import pandas as pd
import pytest

from robotics_pipeline.demo import create_demo_inputs
from robotics_pipeline.ingest import standardize_frame
from robotics_pipeline.pipeline import run_pipeline
from robotics_pipeline.validate import validate_and_measure, independent_snapshot_check

CONFIG = {"datasets": {
    "pusht": {"display_name": "PushT", "expected_fps": 10.0},
    "aloha_sim": {"display_name": "ALOHA Sim", "expected_fps": 50.0},
}}


def test_standardize_schema():
    raw = pd.DataFrame({"episode_index": [0, 0], "frame_index": [0, 1],
                        "timestamp": [0.0, 0.1], "observation.state": [[1, 2], [2, 3]],
                        "action": [[0], [1]]})
    out = standardize_frame(raw, "pusht")
    assert {"dataset", "timestamp_s", "state_json", "action_json"}.issubset(out.columns)
    assert out.loc[0, "dataset"] == "pusht"


def test_demo_pipeline_snapshot(tmp_path):
    demo = tmp_path / "demo"
    create_demo_inputs(demo)
    frames = []
    for name in ("pusht", "aloha_sim"):
        raw = pd.read_csv(demo / f"{name}_synthetic_demo.csv")
        frames.append(standardize_frame(raw, name, {"source_format": "synthetic_demo"}))
    result = run_pipeline(pd.concat(frames, ignore_index=True), CONFIG, tmp_path / "out")
    assert result["metrics"]["overall_status"] == "PASS"
    assert result["snapshot"]["independent_validation"] == "PASS"
    assert (tmp_path / "out" / "sampling_rate.png").exists()


def test_duplicate_timestamps_fail():
    raw = pd.DataFrame({"episode_index": [0, 0], "frame_index": [0, 1],
                        "timestamp": [0.0, 0.0], "observation.state": [[1], [2]],
                        "action": [[0], [1]]})
    data = standardize_frame(raw, "pusht")
    _, metrics, _ = validate_and_measure(data, CONFIG)
    assert metrics["overall_status"] == "FAIL"


def test_snapshot_hash_detects_tampering(tmp_path):
    data = pd.DataFrame({"dataset": ["pusht"], "episode_index": [0], "frame_index": [0],
                         "timestamp_s": [0.0], "state_json": ["[1]"], "action_json": ["[0]"],
                         "coordinate_frame": ["unspecified"], "position_unit": ["unspecified"],
                         "angle_unit": ["unspecified"], "task": ["test"], "source_format": ["test"]})
    result = run_pipeline(data, CONFIG, tmp_path / "out")
    snap = Path(result["snapshot_dir"])
    manifest = json.loads((snap / "manifest.json").read_text())
    with (snap / manifest["table_file"]).open("ab") as f:
        f.write(b"tamper")
    assert independent_snapshot_check(snap)["independent_validation"] == "FAIL"
