"""Orchestration: collect data from the 'real' robot, ingest, identify, evaluate."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import (PARQUET_DIR, RAW_DIR, RESULTS_DIR, config_hash, git_commit, load_robot_cfg, load_yaml)
from ..data.ingest import ingest_csv
from ..data.schema import raw_columns
from ..real_robot import RealRobot, load_truth, write_truth
from ..sim import PlantParams, Sim, joint_limits, nominal_params
from .excitation import make_trajectory
from .fit import Trajectory, identify, rmse_per_joint

N = 7


def robot_id_and_hash(cfg: dict) -> tuple[str, str]:
    return "panda_sim_real", config_hash({"control": cfg["control"], "model": cfg["model"]})


def collect() -> list[Path]:
    """Generate excitation trajectories, run them on the 'real' robot, write raw CSV logs."""
    cfg, scfg = load_robot_cfg(), load_yaml("sysid.yaml")
    write_truth(cfg)  # (re)generate the hidden truth deterministically from the seed
    robot = RealRobot(cfg)
    ex = scfg["excitation"]
    rng = np.random.default_rng(ex["seed"])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for f in RAW_DIR.glob("*.csv"):
        f.unlink()
    paths = []
    episodes = [("fit", i) for i in range(ex["n_fit"])] + [("val", i) for i in range(ex["n_val"])]
    for k, (split, i) in enumerate(episodes):
        kind = ex["kinds"][k % len(ex["kinds"])]
        sp = make_trajectory(kind, rng, robot.home, robot.q_lo, robot.q_hi, ex["duration_s"],
                             cfg["control"]["rate_hz"], ex["margin_rad"])
        out = robot.rollout(sp, seed=1000 + k)
        cols = {"timestamp": out["t"]}
        for s in ("q", "dq", "tau", "cmd"):
            for j in range(N):
                cols[f"{s}_{j}"] = out[s][:, j]
        df = pd.DataFrame(cols)[raw_columns(N)]
        p = RAW_DIR / f"{split}_{i:02d}_{kind}.csv"
        df.to_csv(p, index=False)
        paths.append(p)
    print(f"collected {len(paths)} raw logs -> {RAW_DIR}")
    return paths


def ingest_all() -> list[Path]:
    cfg = load_robot_cfg()
    lo, hi = joint_limits(cfg)
    rid, h = robot_id_and_hash(cfg)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    for f in PARQUET_DIR.glob("*.parquet"):
        f.unlink()
    outs = [ingest_csv(p, PARQUET_DIR, rid, h, cfg["control"]["rate_hz"], lo, hi) for p in sorted(RAW_DIR.glob("*.csv"))]
    print(f"ingested + validated {len(outs)} logs -> {PARQUET_DIR}")
    return outs


def load_trajs(split: str) -> list[Trajectory]:
    trajs = []
    for p in sorted(PARQUET_DIR.glob(f"{split}_*.parquet")):
        df = pd.read_parquet(p)
        g = lambda s: df[[f"{s}_{j}" for j in range(N)]].to_numpy()
        trajs.append(Trajectory(p.stem, g("cmd"), g("q"), g("dq")))
    if not trajs:
        raise FileNotFoundError(f"no '{split}' parquet logs in {PARQUET_DIR}; run collect + ingest first")
    return trajs


def run_sysid() -> dict:
    from .. import plots  # local import keeps matplotlib optional for library users

    cfg, scfg = load_robot_cfg(), load_yaml("sysid.yaml")
    sim = Sim(cfg)
    nominal = nominal_params(cfg)
    fit_trajs, val_trajs = load_trajs("fit"), load_trajs("val")
    print(f"fit episodes: {[t.episode_id for t in fit_trajs]}\nval episodes: {[t.episode_id for t in val_trajs]}")

    t0 = time.time()
    result = identify(sim, fit_trajs, nominal, scfg)
    ident: PlantParams = result["params"]
    fit_time = time.time() - t0

    # evaluation on HELD-OUT trajectories only (both before and after use the same latency
    # handling: 'before' is the untouched nominal model, 'after' is identified incl. latency)
    before = rmse_per_joint(sim, nominal, val_trajs)
    after = rmse_per_joint(sim, ident, val_trajs)
    # also report: params fitted but latency left at 0, to show how much latency matters
    no_lat = rmse_per_joint(sim, PlantParams(ident.damping, ident.frictionloss, ident.armature, 0), val_trajs)

    truth = load_truth()  # evaluation only
    comp = {}
    for name in ("damping", "frictionloss", "armature"):
        tv, nv, iv = getattr(truth, name), getattr(nominal, name), getattr(ident, name)
        comp[name] = {
            "true": tv.tolist(), "nominal": nv.tolist(), "identified": iv.tolist(),
            "nominal_abs_pct_err": (100 * np.abs(nv - tv) / tv).tolist(),
            "identified_abs_pct_err": (100 * np.abs(iv - tv) / tv).tolist(),
        }

    summary = {
        "git_commit": git_commit(),
        "fit_seconds": round(fit_time, 1),
        "latency_steps": {"true": truth.latency_steps, "identified": ident.latency_steps},
        "heldout_rmse_rad": {
            "before": before.tolist(), "after": after.tolist(), "after_without_latency": no_lat.tolist(),
            "mean_before": float(before.mean()), "mean_after": float(after.mean()),
            "mean_reduction_pct": float(100 * (1 - after.mean() / before.mean())),
        },
        "params": comp,
        "history": result["history"],
    }
    out_dir = RESULTS_DIR / "sysid"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sysid_result.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "identified_params.json").write_text(json.dumps(ident.to_dict(), indent=2))

    plots.plot_sysid(sim, nominal, ident, val_trajs, summary, out_dir)
    print(f"\nHeld-out RMSE [rad], mean over joints: {before.mean():.4f} -> {after.mean():.4f} "
          f"({summary['heldout_rmse_rad']['mean_reduction_pct']:.1f}% lower)")
    for name, c in comp.items():
        print(f"{name:13s} mean |err| vs truth: nominal {np.mean(c['nominal_abs_pct_err']):5.1f}%  "
              f"identified {np.mean(c['identified_abs_pct_err']):5.1f}%")
    print(f"latency: true {truth.latency_steps} steps, identified {ident.latency_steps} steps; fit took {fit_time:.0f}s")
    return summary
