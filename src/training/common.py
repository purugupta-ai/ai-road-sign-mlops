"""Pieces shared by the training scripts: seeding, provenance, resource use."""
from __future__ import annotations

import json
import os
import platform
import random
import time
from pathlib import Path

from src.validation.common import git_info, resolve


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def code_version() -> dict:
    """Git commit of the code. On Kaggle there is no .git folder, so the launcher passes it in."""
    env_commit = os.environ.get("PIPELINE_GIT_COMMIT")
    if env_commit:
        return {"git_commit": env_commit, "git_dirty": os.environ.get("PIPELINE_GIT_DIRTY", "unknown")}
    return git_info()


def data_fingerprints(cfg: dict) -> dict:
    """Split and raw-data fingerprints recorded with the split (None when the file is missing)."""
    path = resolve(cfg["split"]["out_dir"]) / "split_summary.json"
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
        return {"split_fingerprint": summary.get("split_fingerprint"), "dataset_fingerprint": summary.get("dataset_fingerprint")}
    except (OSError, ValueError):
        return {"split_fingerprint": None, "dataset_fingerprint": None}


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class ResourceMeter:
    """Wall time, GPU and memory use of one training run."""

    def __init__(self):
        self.started = time.time()

    def snapshot(self) -> dict:
        info = {"train_seconds": round(time.time() - self.started, 1), "cpu_count": os.cpu_count() or 0,
                "python": platform.python_version(), "platform": platform.platform()}
        try:
            import psutil
            info["ram_used_mb"] = round(psutil.Process().memory_info().rss / 1e6, 1)
        except ImportError:
            pass
        try:
            import torch
            info["torch"] = torch.__version__
            if torch.cuda.is_available():
                info["gpu_name"] = torch.cuda.get_device_name(0)
                info["gpu_peak_memory_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
            else:
                info["gpu_name"] = "none"
        except ImportError:
            pass
        return info
