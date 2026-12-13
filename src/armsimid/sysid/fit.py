"""System identification: fit damping / frictionloss / armature (+ command latency) so the
simulation reproduces logged closed-loop behaviour of the real arm.

Method
------
For candidate parameters we *replay the logged setpoints* through the same closed-loop
controller in simulation and compare simulated q, dq to the measured ones. Residuals go to
scipy.optimize.least_squares (trust-region reflective, bounded). Latency is an integer
number of control steps, so it is found by grid search and alternated with the continuous fit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..sim import PlantParams, Sim


@dataclass
class Trajectory:
    episode_id: str
    cmd: np.ndarray  # (T, n) logged setpoints
    q: np.ndarray    # (T, n) measured positions
    dq: np.ndarray   # (T, n) measured velocities


def simulate(sim: Sim, params: PlantParams, traj: Trajectory) -> dict[str, np.ndarray]:
    sim.set_params(params)
    return sim.rollout(traj.cmd, seed=0)


def residuals(sim: Sim, params: PlantParams, trajs: list[Trajectory], sigma_q: float, sigma_dq: float) -> np.ndarray:
    parts = []
    for tr in trajs:
        out = simulate(sim, params, tr)
        parts.append(((out["q"] - tr.q) / sigma_q).ravel())
        parts.append(((out["dq"] - tr.dq) / sigma_dq).ravel())
    return np.concatenate(parts)


def rmse_per_joint(sim: Sim, params: PlantParams, trajs: list[Trajectory]) -> np.ndarray:
    """RMSE of q [rad] per joint, pooled over trajectories."""
    se, count = 0.0, 0
    for tr in trajs:
        out = simulate(sim, params, tr)
        se = se + ((out["q"] - tr.q) ** 2).sum(axis=0)
        count += len(tr.q)
    return np.sqrt(se / count)


def estimate_latency(sim: Sim, params: PlantParams, trajs: list[Trajectory], grid: list[int], sq: float, sdq: float):
    scores = {}
    for L in grid:
        p = PlantParams(params.damping, params.frictionloss, params.armature, latency_steps=int(L))
        r = residuals(sim, p, trajs, sq, sdq)
        scores[int(L)] = float(np.sqrt(np.mean(r**2)))
    best = min(scores, key=scores.get)
    return best, scores


def identify(sim: Sim, trajs: list[Trajectory], nominal: PlantParams, cfg: dict, log=print) -> dict:
    f = cfg["fit"]
    sq, sdq = f["sigma_q"], f["sigma_dq"]
    x_nom = nominal.vector()
    lo, hi = x_nom * f["lower_scale"], x_nom * f["upper_scale"]
    x = x_nom.copy()
    L = nominal.latency_steps
    history = []

    for rnd in range(int(f["rounds"])):
        cur = PlantParams.from_vector(x, latency_steps=L)
        L, scores = estimate_latency(sim, cur, trajs, f["latency_grid"], sq, sdq)
        log(f"[round {rnd}] latency search -> {L} steps ({L * sim.dt * 1e3:.1f} ms)  scores={ {k: round(v, 2) for k, v in scores.items()} }")

        def fun(xv: np.ndarray) -> np.ndarray:
            p = PlantParams.from_vector(xv, latency_steps=L)
            r = residuals(sim, p, trajs, sq, sdq)
            reg = f["reg_weight"] * (xv - x_nom) / x_nom  # weak prior toward the datasheet values
            return np.concatenate([r, reg * np.sqrt(len(r)) / np.sqrt(len(xv))])

        res = least_squares(
            fun, x, bounds=(lo, hi), x_scale=x_nom, diff_step=f["diff_step"],
            max_nfev=int(f["max_nfev"]), verbose=0,
        )
        x = res.x
        rms = float(np.sqrt(np.mean(fun(x) ** 2)))
        log(f"[round {rnd}] least_squares: nfev={res.nfev} status={res.status} rms_normalised_residual={rms:.3f}")
        history.append({"round": rnd, "latency_steps": int(L), "rms": rms, "nfev": int(res.nfev)})

    # final latency check with the converged continuous parameters
    L, _ = estimate_latency(sim, PlantParams.from_vector(x, latency_steps=L), trajs, f["latency_grid"], sq, sdq)
    ident = PlantParams.from_vector(x, latency_steps=L)
    return {"params": ident, "history": history}
