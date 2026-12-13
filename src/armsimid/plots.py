"""All matplotlib figures (headless)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_sysid(sim, nominal, ident, val_trajs, summary, out_dir: Path) -> None:
    from .sysid.fit import simulate

    j = np.arange(7) + 1
    r = summary["heldout_rmse_rad"]

    # 1. RMSE per joint before / after
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.38
    ax.bar(j - w / 2, r["before"], w, label="nominal model")
    ax.bar(j + w / 2, r["after"], w, label="identified model")
    ax.set_xlabel("joint")
    ax.set_ylabel("held-out position RMSE [rad]")
    ax.set_yscale("log")
    ax.set_title(f"Held-out RMSE: {r['mean_reduction_pct']:.0f}% lower on average")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "rmse_before_after.png", dpi=150)
    plt.close(fig)

    # 2. time series overlay for one held-out trajectory (worst nominal joint)
    tr = val_trajs[0]
    nom_out, id_out = simulate(sim, nominal, tr), simulate(sim, ident, tr)
    jj = int(np.argmax(np.sqrt(((nom_out["q"] - tr.q) ** 2).mean(0))))
    t = np.arange(len(tr.q)) * sim.dt
    fig, axs = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    axs[0].plot(t, tr.q[:, jj], "k", lw=1.5, label="real (logged)")
    axs[0].plot(t, nom_out["q"][:, jj], "r--", label="nominal sim")
    axs[0].plot(t, id_out["q"][:, jj], "g-", lw=1, label="identified sim")
    axs[0].set_ylabel(f"q{jj + 1} [rad]")
    axs[0].legend(ncol=3)
    axs[0].set_title(f"Held-out trajectory {tr.episode_id}")
    axs[1].plot(t, nom_out["q"][:, jj] - tr.q[:, jj], "r", label="nominal error")
    axs[1].plot(t, id_out["q"][:, jj] - tr.q[:, jj], "g", label="identified error")
    axs[1].set_ylabel("error [rad]")
    axs[1].set_xlabel("time [s]")
    axs[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "trajectory_overlay.png", dpi=150)
    plt.close(fig)

    # 3. parameter recovery
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, name in zip(axs, ("damping", "frictionloss", "armature")):
        c = summary["params"][name]
        ax.plot(j, c["true"], "ko-", label="true (hidden)")
        ax.plot(j, c["nominal"], "r^--", label="nominal")
        ax.plot(j, c["identified"], "gs-", label="identified")
        ax.set_title(name)
        ax.set_xlabel("joint")
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "parameter_recovery.png", dpi=150)
    plt.close(fig)


def plot_benchmark(summary_rows: list[dict], out_dir: Path) -> None:
    conds = [r["condition"] for r in summary_rows if r["condition"] != "real"]
    gap = [r["ee_path_rmse_mm_mean"] for r in summary_rows if r["condition"] != "real"]
    err = [r["ee_path_rmse_mm_std"] for r in summary_rows if r["condition"] != "real"]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(conds, gap, yerr=err, capsize=4, color=["tab:red", "tab:green"][: len(conds)])
    ax.set_ylabel("EE path RMSE vs real [mm]")
    ax.set_title("Sim-to-real gap (lower is better)")
    fig.tight_layout()
    fig.savefig(out_dir / "sim2real_gap.png", dpi=150)
    plt.close(fig)


def plot_jitter(series: dict[str, np.ndarray], rate_hz: float, out_path: Path) -> None:
    period_ms = 1e3 / rate_hz
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    all_v = np.concatenate(list(series.values()))
    hi = min(all_v.max(), 10 * period_ms)
    bins = np.linspace(0, hi, 120)
    for label, p in series.items():
        axs[0].hist(p / 1e6, bins=bins, histtype="step", label=label, lw=1.5)
    axs[0].set_yscale("log")
    axs[0].axvline(period_ms, color="k", ls=":", lw=0.8)
    axs[0].set_xlabel("loop period [ms]")
    axs[0].set_ylabel("count (log)")
    axs[0].set_title(f"{rate_hz:.0f} Hz control loop period")
    axs[0].legend()
    labels = list(series)
    axs[1].boxplot([(series[k] / 1e6) - period_ms for k in labels], showfliers=False)
    axs[1].set_xticks(range(1, len(labels) + 1))
    axs[1].set_xticklabels(labels)
    axs[1].set_ylabel("period error [ms]")
    axs[1].set_title("Period deviation (outliers hidden; see table for max)")
    plt.setp(axs[1].get_xticklabels(), rotation=20)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
