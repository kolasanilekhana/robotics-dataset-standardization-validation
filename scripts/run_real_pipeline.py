"""Download the official datasets and run the real-data pipeline."""
from download_datasets import main as download_main
from pathlib import Path
import subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
download_main()
subprocess.run([sys.executable, "-m", "robotics_pipeline.cli", "--input-dir", "data/raw", "--output-dir", "results"], cwd=ROOT, check=True)
