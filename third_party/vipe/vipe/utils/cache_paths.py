from __future__ import annotations

import os
from pathlib import Path


WORLDODYSSEY_ROOT = Path(__file__).resolve().parents[3]
WORLDODYSSEY_CACHE_DIR = WORLDODYSSEY_ROOT / ".cache"

TORCH_HOME_DIR = Path(os.environ.get("TORCH_HOME", WORLDODYSSEY_CACHE_DIR / "torch"))
TORCH_HUB_CHECKPOINTS_DIR = TORCH_HOME_DIR / "hub" / "checkpoints"

HF_HOME_DIR = Path(os.environ.get("HF_HOME", WORLDODYSSEY_CACHE_DIR / "huggingface"))
HF_HUB_DIR = HF_HOME_DIR / "hub"

VIPE_MODEL_DIR_DEFAULT = WORLDODYSSEY_CACHE_DIR / "vipe" / "models"


def get_vipe_model_dir() -> Path:
    configured = os.environ.get("VIPE_MODEL_DIR")
    return Path(configured).expanduser() if configured else VIPE_MODEL_DIR_DEFAULT


def get_hf_model_snapshot_dir(repo_id: str) -> Path | None:
    repo_dir = HF_HUB_DIR / f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    latest_link = snapshots_dir / "latest"

    if latest_link.is_dir():
        return latest_link

    if snapshots_dir.is_dir():
        snapshots = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
        if snapshots:
            return snapshots[-1]

    return None