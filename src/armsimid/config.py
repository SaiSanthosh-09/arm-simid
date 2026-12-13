"""Config loading, repo paths, hashing and git metadata."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "real"
PARQUET_DIR = DATA_DIR / "parquet"
HIDDEN_DIR = DATA_DIR / "hidden"
RESULTS_DIR = ROOT / "results"


def load_yaml(name: str) -> dict:
    path = Path(name)
    if not path.is_absolute():
        path = CONFIG_DIR / name
    with open(path) as f:
        return yaml.safe_load(f)


def load_robot_cfg() -> dict:
    return load_yaml("robot.yaml")


def config_hash(obj) -> str:
    """Short, stable hash of any JSON-serialisable config."""
    blob = json.dumps(obj, sort_keys=True, default=lambda o: np.asarray(o).tolist())
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        commit = out.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def model_path(cfg: dict) -> Path:
    p = ROOT / cfg["model"]["menagerie_dir"] / cfg["model"]["xml"]
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Run scripts/setup_menagerie.sh to download MuJoCo Menagerie."
        )
    return p


def as_vec(x, n: int = 7) -> np.ndarray:
    """Broadcast a scalar or list to a length-n float vector."""
    a = np.asarray(x, dtype=float)
    return np.full(n, float(a)) if a.ndim == 0 else a.astype(float)
