"""Download official LeRobot PushT and ALOHA Sim tabular data (videos excluded)."""
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "pusht": "lerobot/pusht",
    "aloha_sim": "lerobot/aloha_sim_transfer_cube_human",
}

def main() -> None:
    raw_root = ROOT / "data" / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    for folder, repo_id in TARGETS.items():
        destination = raw_root / folder
        print(f"Downloading official dataset {repo_id} -> {destination}")
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(destination),
            allow_patterns=["meta/**", "data/**/*.parquet", "README.md"],
            ignore_patterns=["videos/**"],
        )
    print("Downloads complete. Run the real-data pipeline with:")
    print("python -m robotics_pipeline.cli --input-dir data/raw --output-dir results")

if __name__ == "__main__":
    main()
