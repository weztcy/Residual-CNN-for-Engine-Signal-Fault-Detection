"""Utility functions for seeding, hashing, environment metadata, and I/O."""

import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def set_global_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch (if available)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def compute_series_hash(series: np.ndarray) -> str:
    """Compute canonical SHA-256 hash for a 1D float64 waveform array."""
    canonical = np.ascontiguousarray(series, dtype=np.float64)
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def save_json(data: Any, path: Path) -> None:
    """Write JSON to disk with UTF-8 encoding and pretty formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Any:
    """Load JSON from disk using UTF-8 encoding."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_environment_metadata() -> dict[str, Any]:
    """Collect Python, OS, hardware, and library version metadata."""
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    packages = {}
    for pkg in ("numpy", "pandas", "scipy", "sklearn", "torch", "matplotlib", "streamlit", "plotly"):
        try:
            mod = __import__(pkg)
            packages[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            packages[pkg] = "not_installed"
    meta["packages"] = packages

    try:
        import torch

        meta["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            meta["cuda_device_name"] = torch.cuda.get_device_name(0)
            meta["cuda_device_count"] = torch.cuda.device_count()
            meta["cuda_version"] = torch.version.cuda
        else:
            meta["cuda_device_name"] = None
    except ImportError:
        meta["cuda_available"] = False
        meta["cuda_device_name"] = None
    return meta
