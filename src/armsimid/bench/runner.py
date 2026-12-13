"""Reproducible benchmark runner: config + seed in, results table + git commit out."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RESULTS_DIR, config_hash, git_commit, load_robot_cfg, load_yaml
from ..real_robot import load_truth
from ..sim import PlantParams, Sim, nominal_params
from .tasks import run_episode, sample_targets

IDENT_FILE = RESULTS_DIR / "sysid" / "identified_params.json"


def build_conditions(cfg: dict) -> dict[str, PlantParams]:
    if not IDENT_FILE.exists():
        raise FileNotFoundError(f"{IDENT_FILE} missing: run `armsimid sysid` first")
    ident = PlantParams.from_dict(json.loads(IDENT_FILE.read_text()))
    return {
        "real": load_truth(),            # noisy, delayed, true params (stand-in for hardware)
        "sim_nominal": nominal_params(cfg),  # datasheet guess, no latency, no noise
        "sim_identified": PlantParams(       # identified params + latency, no noise
            ident.damping, ident.frictionloss, ident.armature, ident.latency_steps
        ),
    }


def run_benchmark(out_dir: Path | None = None, bench_cfg: dict | None = None) -> pd.DataFrame:
    from .. import plots

    cfg = load_robot_cfg()
    bcfg = bench_cfg or load_yaml("benchmark.yaml")
    out_dir = out_dir or RESULTS_DIR / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    conditions = build_conditions(cfg)
    sim = Sim(cfg)
    targets = sample_targets(sim, bcfg["episodes"], bcfg["seed"], bcfg["target_spread_rad"], bcfg["min_target_dist_m"])

    rows, paths = [], {c: [] for c in conditions}
    for cond, params in conditions.items():
        sim.set_params(params)
        for i, tgt in enumerate(targets):
            r = run_episode(sim, tgt, seed=bcfg["seed"] * 100_000 + i, bcfg=bcfg)
            paths[cond].append(r.pop("ee_path"))
            rows.append({"condition": cond, "episode": i, **{f"target_{a}": v for a, v in zip("xyz", tgt)}, **r})
        print(f"  finished condition {cond}")
    df = pd.DataFrame(rows)

    # sim-to-real gap: same target, same seed, compare against the 'real' run
    gap = []
    for cond in conditions:
        for i in range(len(targets)):
            d = np.linalg.norm(paths[cond][i] - paths["real"][i], axis=1)
            gap.append(float(1e3 * np.sqrt(np.mean(d**2))))
    df["ee_path_rmse_to_real_mm"] = gap
    df.to_csv(out_dir / "episodes.csv", index=False)

    summary = []
    real = df[df.condition == "real"].set_index("episode")
    for cond in conditions:
        d = df[df.condition == cond].set_index("episode")
        row = {
            "condition": cond,
            "success_rate": float(d.success.mean()),
            "time_to_goal_s_mean": float(d.time_to_goal_s.mean()),
            "final_err_mm_mean": float(d.final_err_mm.mean()),
            "tracking_rms_rad_mean": float(d.tracking_rms_rad.mean()),
            "ee_path_rmse_mm_mean": float(d.ee_path_rmse_to_real_mm.mean()),
            "ee_path_rmse_mm_std": float(d.ee_path_rmse_to_real_mm.std()),
            "abs_time_to_goal_gap_s": float((d.time_to_goal_s - real.time_to_goal_s).abs().mean()),
            "abs_success_gap": float(abs(d.success.mean() - real.success.mean())),
        }
        summary.append(row)
    sdf = pd.DataFrame(summary)
    sdf.to_csv(out_dir / "summary.csv", index=False)

    meta = {
        "git_commit": git_commit(),
        "benchmark_config": bcfg,
        "benchmark_config_hash": config_hash(bcfg),
        "robot_config_hash": config_hash(cfg),
        "episodes": bcfg["episodes"],
        "seed": bcfg["seed"],
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "summary.md").write_text(_markdown(sdf, meta))
    plots.plot_benchmark(summary, out_dir)
    print((out_dir / "summary.md").read_text())
    return df


def _markdown(sdf: pd.DataFrame, meta: dict) -> str:
    cols = {
        "condition": "condition", "success_rate": "success", "time_to_goal_s_mean": "time-to-goal [s]",
        "final_err_mm_mean": "final err [mm]", "tracking_rms_rad_mean": "tracking RMS [rad]",
        "ee_path_rmse_mm_mean": "EE path RMSE vs real [mm]", "abs_time_to_goal_gap_s": "|time-to-goal gap| [s]",
    }
    t = sdf[list(cols)].rename(columns=cols)
    head = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    body = "".join("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |\n" for r in t.itertuples(index=False))
    return (f"### Benchmark ({meta['episodes']} episodes, seed {meta['seed']}, commit {meta['git_commit']}, "
            f"config {meta['benchmark_config_hash']})\n\n{head}{body}")
