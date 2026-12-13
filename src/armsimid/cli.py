"""Command-line entry point:  armsimid <command>  (or python -m armsimid.cli <command>)."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import RESULTS_DIR, load_yaml


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="armsimid", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("collect", help="generate excitation data on the 'real' robot (raw CSV)")
    sub.add_parser("ingest", help="validate raw CSV and convert to Parquet")
    sub.add_parser("sysid", help="identify parameters, evaluate on held-out data, make plots")
    sub.add_parser("bench", help="run the reproducible reaching benchmark")
    sub.add_parser("all", help="collect -> ingest -> sysid -> bench")

    j = sub.add_parser("jitter-run", help="measure control-loop jitter (no ROS)")
    j.add_argument("--label", required=True, help="e.g. normal_idle, rt_stress")
    j.add_argument("--duration", type=float, default=None)
    j.add_argument("--rt", type=int, default=0, help="SCHED_FIFO priority (needs root); 0 = off")
    j.add_argument("--cpu", type=int, default=None, help="pin to this CPU")
    j.add_argument("--out", type=Path, default=None)

    jp = sub.add_parser("jitter-plot", help="compare jitter CSVs (from jitter-run or the ROS2 node)")
    jp.add_argument("csv", nargs="+", type=Path)
    jp.add_argument("--rate", type=float, default=None)

    ex = sub.add_parser("export-traj", help="write an excitation trajectory (.npz) for the ROS2 controller node")
    ex.add_argument("--kind", default="multisine", choices=["multisine", "chirp", "steps"])
    ex.add_argument("--duration", type=float, default=20.0)
    ex.add_argument("--seed", type=int, default=0)
    ex.add_argument("--out", type=Path, default=Path("data/traj/ros_traj.npz"))

    ing = sub.add_parser("ingest-csv", help="validate + convert one external raw CSV to Parquet")
    ing.add_argument("csv", type=Path)
    ing.add_argument("--degrees", action="store_true", help="the CSV stores angles in degrees")

    a = ap.parse_args(argv)

    if a.cmd in ("collect", "ingest", "sysid", "all"):
        from .sysid import run
        if a.cmd in ("collect", "all"):
            run.collect()
        if a.cmd in ("ingest", "all"):
            run.ingest_all()
        if a.cmd in ("sysid", "all"):
            run.run_sysid()
    if a.cmd in ("bench", "all"):
        from .bench.runner import run_benchmark
        run_benchmark()
    if a.cmd == "jitter-run":
        from .bench import jitter
        jc = load_yaml("jitter.yaml")
        dur = a.duration or jc["duration_s"]
        df = jitter.run_loop(jc["rate_hz"], dur, a.rt, a.cpu)
        out = a.out or RESULTS_DIR / "jitter" / f"{a.label}.csv"
        jitter.save(df, out, {"label": a.label, "rate_hz": jc["rate_hz"], "rt_priority": a.rt, "cpu": a.cpu})
        print(f"wrote {out}")
        print(jitter.stats_table({a.label: df}, jc["rate_hz"]).to_string(index=False))
    if a.cmd == "jitter-plot":
        from .bench import jitter
        rate = a.rate or load_yaml("jitter.yaml")["rate_hz"]
        jitter.analyze(a.csv, rate, RESULTS_DIR / "jitter")
    if a.cmd == "export-traj":
        import numpy as np
        from .config import load_robot_cfg
        from .sim import Sim
        from .sysid.excitation import make_trajectory
        cfg = load_robot_cfg()
        sim = Sim(cfg)
        sp = make_trajectory(a.kind, np.random.default_rng(a.seed), sim.home, sim.q_lo, sim.q_hi, a.duration, cfg["control"]["rate_hz"])
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, setpoints=sp)
        print(f"wrote {a.out} with {len(sp)} setpoints")
    if a.cmd == "ingest-csv":
        from .config import PARQUET_DIR, load_robot_cfg
        from .data.ingest import ingest_csv
        from .sim import joint_limits
        from .sysid.run import robot_id_and_hash
        cfg = load_robot_cfg()
        lo, hi = joint_limits(cfg)
        rid, h = robot_id_and_hash(cfg)
        print(ingest_csv(a.csv, PARQUET_DIR, rid, h, cfg["control"]["rate_hz"], lo, hi, a.degrees))


if __name__ == "__main__":
    main()
