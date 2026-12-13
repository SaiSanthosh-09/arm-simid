"""Control-loop timing jitter measurement (no ROS needed) + analysis.

`run_loop` runs a real fixed-rate control loop (MuJoCo plant + PD controller) with absolute
deadlines and records, per iteration, the actual period and the wake-up lateness. Optional
SCHED_FIFO priority and CPU pinning mirror the real-time Linux experiments. The ROS2
controller node writes the same CSV format, so both sources are compared with `plot`.
"""
from __future__ import annotations

import gc
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_robot_cfg
from ..sim import Sim


def setup_rt(rt_priority: int, cpu: int | None) -> dict:
    info = {"sched_fifo": 0, "cpu": cpu}
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    if rt_priority > 0:
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(rt_priority))
            info["sched_fifo"] = rt_priority
        except PermissionError:
            print("WARNING: cannot set SCHED_FIFO (need root or CAP_SYS_NICE); continuing with default scheduler")
    return info


def run_loop(rate_hz: float, duration_s: float, rt_priority: int = 0, cpu: int | None = None, with_sim: bool = True) -> pd.DataFrame:
    period_ns = int(1e9 / rate_hz)
    n_iter = int(duration_s * rate_hz)
    sim = Sim(load_robot_cfg()) if with_sim else None
    setpoint = sim.home.copy() if sim else None
    info = setup_rt(rt_priority, cpu)
    wake = np.zeros(n_iter, dtype=np.int64)
    deadline = np.zeros(n_iter, dtype=np.int64)

    next_t = time.monotonic_ns() + period_ns
    for k in range(n_iter):
        deadline[k] = next_t
        now = time.monotonic_ns()
        if next_t > now:
            time.sleep((next_t - now) / 1e9)
        wake[k] = time.monotonic_ns()
        if sim is not None:  # the control work done every cycle
            sim.sense()
            sim.actuate(setpoint)
        next_t += period_ns
    period = np.diff(wake, prepend=wake[0] - period_ns)
    lateness = wake - deadline
    df = pd.DataFrame({"period_ns": period[1:], "lateness_ns": lateness[1:]})
    df.attrs.update(info)
    return df


class StallWatch:
    """Call tick() once per loop iteration; reports any gap longer than threshold_s."""

    def __init__(self, name: str, threshold_s: float = 0.05, log=print):
        self.name, self.thr, self.log = name, threshold_s, log
        self.last = self.last_cpu = self.last_gc = None
        self.events = []

    def tick(self) -> None:
        now, cpu = time.monotonic_ns(), time.process_time_ns()
        gc2 = gc.get_stats()[2]["collections"]
        if self.last is not None and (now - self.last) > self.thr * 1e9:
            gap, used = (now - self.last) / 1e6, (cpu - self.last_cpu) / 1e6
            ev = {"gap_ms": gap, "cpu_ms": used, "gc_gen2": gc2 - self.last_gc, "wall_start": time.time() - gap / 1e3}
            self.events.append(ev)
            self.log(f"STALL {self.name}: gap={gap:.0f} ms, cpu_used={used:.0f} ms, "
                     f"gc_gen2_collections={ev['gc_gen2']}, wall_start={ev['wall_start']:.3f}")
        self.last, self.last_cpu, self.last_gc = now, cpu, gc2


def save(df: pd.DataFrame, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "kernel": platform.release(), "python": platform.python_version()}
    with open(path, "w") as f:
        for k, v in meta.items():
            f.write(f"# {k}: {v}\n")
        df.to_csv(f, index=False)


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def stats_table(series: dict[str, pd.DataFrame], rate_hz: float) -> pd.DataFrame:
    nominal = 1e9 / rate_hz
    rows = []
    for label, df in series.items():
        p = df["period_ns"].to_numpy(float)
        err = np.abs(p - nominal) / 1e3  # microseconds
        row = {
            "run": label, "samples": len(p), "mean_period_us": p.mean() / 1e3, "std_us": p.std() / 1e3,
            "p99_abs_err_us": np.percentile(err, 99), "p99.9_abs_err_us": np.percentile(err, 99.9),
            "max_abs_err_us": err.max(),
            "missed_deadlines_pct": 100 * float((p > 1.5 * nominal).mean()),
        }
        if "lateness_ns" in df:
            row["p99_lateness_us"] = float(np.percentile(df["lateness_ns"], 99) / 1e3)
            row["max_lateness_us"] = float(df["lateness_ns"].max() / 1e3)
        rows.append(row)
    return pd.DataFrame(rows).round(1)


def analyze(csv_paths: list[Path], rate_hz: float, out_dir: Path) -> pd.DataFrame:
    from .. import plots

    series = {Path(p).stem: load(Path(p)) for p in csv_paths}
    table = stats_table(series, rate_hz)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "jitter_summary.csv", index=False)
    (out_dir / "jitter_summary.md").write_text(table.to_markdown(index=False) if _has_tabulate() else table.to_string(index=False))
    plots.plot_jitter({k: v["period_ns"].to_numpy(float) for k, v in series.items()}, rate_hz, out_dir / "jitter_histogram.png")
    print(table.to_string(index=False))
    return table


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
