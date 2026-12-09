"""Deterministic synthetic fixtures used to smoke-test the pipeline without large downloads."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def create_demo_inputs(output_dir: Path) -> list[Path]:
    """Create clearly labelled synthetic PushT-like and ALOHA-like CSV fixtures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    rng = np.random.default_rng(202603)

    # Synthetic PushT-like 2-D state/action trajectory (not real PushT recordings).
    for dataset, fps, episodes, state_dim, action_dim in [
        ("pusht", 10.0, 3, 5, 2),
        ("aloha_sim", 50.0, 2, 14, 14),
    ]:
        rows = []
        for ep in range(episodes):
            n = 120 if dataset == "pusht" else 180
            base = np.arange(n, dtype=float) / fps
            jitter = rng.normal(0, 0.00015 if dataset == "pusht" else 0.00004, n)
            timestamps = base + jitter
            timestamps[0] = 0.0
            for frame in range(n):
                state = (0.25 * np.sin(frame / 18 + ep) + rng.normal(0, 0.005, state_dim)).tolist()
                action = (0.15 * np.cos(frame / 21 + ep) + rng.normal(0, 0.003, action_dim)).tolist()
                rows.append({
                    "episode_index": ep,
                    "frame_index": frame,
                    "timestamp": timestamps[frame],
                    "observation.state": state,
                    "action": action,
                    "task": "synthetic_push_task" if dataset == "pusht" else "synthetic_bimanual_insertion",
                })
        path = output_dir / f"{dataset}_synthetic_demo.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        written.append(path)
    return written
