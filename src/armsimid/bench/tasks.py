"""Reaching task: damped-least-squares resolved-rate IK on top of the joint controller."""
from __future__ import annotations

import numpy as np

from ..sim import Sim


def sample_targets(sim: Sim, n: int, seed: int, spread: float, min_dist: float) -> np.ndarray:
    """Reachable EE targets: forward kinematics of random joint configs near home."""
    rng = np.random.default_rng(seed)
    ctrl = sim.controller
    start = ctrl.fk(sim.home)
    margin = 0.2
    out = []
    while len(out) < n:
        q = sim.home + rng.uniform(-spread, spread, sim.n)
        q = np.clip(q, sim.q_lo + margin, sim.q_hi - margin)
        p = ctrl.fk(q)
        if np.linalg.norm(p - start) >= min_dist:
            out.append(p)
    return np.array(out)


def dls_step(J: np.ndarray, err: np.ndarray, gain: float, lam: float, vmax: float) -> np.ndarray:
    """Joint velocity from task error using damped least squares: J^T (J J^T + lam^2 I)^-1 v."""
    v = gain * err
    speed = np.linalg.norm(v)
    if speed > vmax:
        v = v * (vmax / speed)
    return J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(3), v)


def run_episode(sim: Sim, target: np.ndarray, seed: int, bcfg: dict) -> dict:
    ik = bcfg["ik"]
    T = int(bcfg["episode_s"] / sim.dt)
    hold_steps = int(bcfg["hold_s"] / sim.dt)
    tol = bcfg["tolerance_m"]
    ctrl = sim.controller
    sim.reset(seed)
    q_des = sim.home.copy()
    ee_path = np.zeros((T, 3))
    err_true = np.zeros(T)
    track = np.zeros(T)
    for k in range(T):
        q, dq = sim.sense()
        err = target - ctrl.fk(q)  # robot believes its own kinematics + encoders
        dq_cmd = dls_step(ctrl.jacobian(q), err, ik["gain"], ik["damping"], ik["vmax"])
        q_des = np.clip(q_des + dq_cmd * sim.dt, sim.q_lo + 0.05, sim.q_hi - 0.05)
        sim.actuate(q_des)
        ee_path[k] = sim.ee_pos()
        err_true[k] = np.linalg.norm(target - ee_path[k])
        track[k] = np.linalg.norm(q_des - q)
    inside = err_true < tol
    # first time the EE stays inside the tolerance ball for hold_s
    run, t_goal = 0, np.nan
    for k, ok in enumerate(inside):
        run = run + 1 if ok else 0
        if run >= hold_steps:
            t_goal = (k - hold_steps + 1) * sim.dt
            break
    return {
        "success": bool(np.isfinite(t_goal)),
        "time_to_goal_s": float(t_goal) if np.isfinite(t_goal) else float(bcfg["episode_s"]),
        "final_err_mm": float(1e3 * err_true[-1]),
        "tracking_rms_rad": float(np.sqrt(np.mean(track**2))),
        "ee_path": ee_path,
    }
