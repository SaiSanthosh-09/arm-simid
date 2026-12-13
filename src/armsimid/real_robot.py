"""The stand-in "real" robot.

A perturbed copy of the nominal model (different damping / friction / armature) with
command latency and sensor noise. The true values are written to data/hidden/ and are
only read by `collect` (to build the plant) and by the final evaluation. The system
identification code never touches them.
"""
from __future__ import annotations

import json

import numpy as np

from .config import HIDDEN_DIR, load_robot_cfg
from .sim import PlantParams, Sim, nominal_params

TRUTH_FILE = HIDDEN_DIR / "real_truth.json"


def generate_truth(cfg: dict) -> PlantParams:
    r = cfg["real"]
    rng = np.random.default_rng(r["seed"])
    nom = nominal_params(cfg)
    n = cfg["model"]["n_joints"]

    def scaled(base, key):
        lo, hi = r["scale_range"][key]
        return base * rng.uniform(lo, hi, n)

    return PlantParams(
        damping=scaled(nom.damping, "damping"),
        frictionloss=scaled(nom.frictionloss, "frictionloss"),
        armature=scaled(nom.armature, "armature"),
        latency_steps=int(r["latency_steps"]),
        q_noise_std=float(r["noise"]["q_std"]),
        dq_noise_std=float(r["noise"]["dq_std"]),
    )


def write_truth(cfg: dict | None = None) -> PlantParams:
    cfg = cfg or load_robot_cfg()
    truth = generate_truth(cfg)
    HIDDEN_DIR.mkdir(parents=True, exist_ok=True)
    TRUTH_FILE.write_text(json.dumps(truth.to_dict(), indent=2))
    return truth


def load_truth() -> PlantParams:
    if not TRUTH_FILE.exists():
        write_truth()
    return PlantParams.from_dict(json.loads(TRUTH_FILE.read_text()))


class RealRobot(Sim):
    """The 'hardware'. Same interface a real robot driver would expose."""

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or load_robot_cfg()
        super().__init__(cfg, load_truth())
