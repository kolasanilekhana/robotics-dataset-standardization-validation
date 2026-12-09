"""Command-line interface."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .demo import create_demo_inputs
from .ingest import read_input_root
from .pipeline import run_pipeline

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardize and validate robotics datasets.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic synthetic smoke-test fixtures.")
    parser.add_argument("--input-dir", type=Path, help="Folder containing pusht/ and aloha_sim/ LeRobot exports.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "datasets.json")
    args = parser.parse_args()
    if not args.demo and args.input_dir is None:
        parser.error("Choose --demo or provide --input-dir with pusht/ and aloha_sim/ folders.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.demo:
        demo_dir = ROOT / "data" / "demo"
        create_demo_inputs(demo_dir)
        # Read each synthetic fixture separately, preserving its dataset identity.
        from .ingest import standardize_frame
        import pandas as pd
        pieces = []
        for name in ("pusht", "aloha_sim"):
            raw = pd.read_csv(demo_dir / f"{name}_synthetic_demo.csv")
            pieces.append(standardize_frame(raw, name, {"source_format": "synthetic_demo"}))
        data = pd.concat(pieces, ignore_index=True)
        provenance = {"mode": "synthetic_demo", "warning": "Synthetic fixtures only; not real PushT or ALOHA recordings."}
    else:
        data = read_input_root(args.input_dir, config)
        provenance = {"mode": "local_dataset_import", "input_dir": str(args.input_dir.resolve())}
    result = run_pipeline(data, config, args.output_dir, provenance)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
