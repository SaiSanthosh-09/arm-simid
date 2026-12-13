"""MuJoCo wrapper: plant (with latency + sensor noise) and joint-space controller.

Architecture
------------
Controller : tau = kp*(q_des - q) - kd*dq + g(q)       (g from the controller's own nominal model)
Sim        : torque-driven MuJoCo plant. Joint damping / frictionloss / armature are the
             parameters that system identification recovers. Command latency (in control
             steps) and sensor noise model what a real robot adds.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .config import as_vec, model_path

PARAM_NAMES = ("damping", "frictionloss", "armature")


@dataclass
class PlantParams:
    damping: np.ndarray
    frictionloss: np.ndarray
    armature: np.ndarray
    latency_steps: int = 0
    q_noise_std: float = 0.0
    dq_noise_std: float = 0.0

    def vector(self) -> np.ndarray:
        return np.concatenate([self.damping, self.frictionloss, self.armature])

    @staticmethod
    def from_vector(x: np.ndarray, **kw) -> "PlantParams":
        n = len(x) // 3
        return PlantParams(x[:n].copy(), x[n : 2 * n].copy(), x[2 * n :].copy(), **kw)

    def to_dict(self) -> dict:
        return {
            "damping": self.damping.tolist(),
            "frictionloss": self.frictionloss.tolist(),
            "armature": self.armature.tolist(),
            "latency_steps": int(self.latency_steps),
            "q_noise_std": float(self.q_noise_std),
            "dq_noise_std": float(self.dq_noise_std),
        }

    @staticmethod
    def from_dict(d: dict) -> "PlantParams":
        return PlantParams(
            np.asarray(d["damping"], float),
            np.asarray(d["frictionloss"], float),
            np.asarray(d["armature"], float),
            int(d.get("latency_steps", 0)),
            float(d.get("q_noise_std", 0.0)),
            float(d.get("dq_noise_std", 0.0)),
        )


def nominal_params(cfg: dict) -> PlantParams:
    n = cfg["model"]["n_joints"]
    nom = cfg["nominal"]
    return PlantParams(as_vec(nom["damping"], n), as_vec(nom["frictionloss"], n), as_vec(nom["armature"], n))


def _load_model(cfg: dict) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(model_path(cfg)))


def joint_limits(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    m = _load_model(cfg)
    n = cfg["model"]["n_joints"]
    return m.jnt_range[:n, 0].copy(), m.jnt_range[:n, 1].copy()


class Controller:
    """Joint-space PD + gravity compensation. Owns a private nominal model for gravity."""

    def __init__(self, cfg: dict):
        c = cfg["control"]
        self.n = cfg["model"]["n_joints"]
        self.kp = as_vec(c["kp"], self.n)
        self.kd = as_vec(c["kd"], self.n)
        self.tau_limit = as_vec(c["tau_limit"], self.n)
        self.gravity_comp = bool(c.get("gravity_comp", True))
        self.model = _load_model(cfg)
        self.data = mujoco.MjData(self.model)
        self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, cfg["model"]["ee_site"])
        self._jacp = np.zeros((3, self.model.nv))

    def gravity(self, q: np.ndarray) -> np.ndarray:
        self.data.qpos[: self.n] = q
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.data.qfrc_bias[: self.n].copy()

    def compute(self, q: np.ndarray, dq: np.ndarray, q_des: np.ndarray) -> np.ndarray:
        tau = self.kp * (q_des - q) - self.kd * dq
        if self.gravity_comp:
            tau = tau + self.gravity(q)
        return np.clip(tau, -self.tau_limit, self.tau_limit)

    # --- kinematics of the controller's own model (what a real robot would know) ---
    def fk(self, q: np.ndarray) -> np.ndarray:
        self.data.qpos[: self.n] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.ee_id].copy()

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        self.data.qpos[: self.n] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self._jacp, None, self.ee_id)
        return self._jacp[:, : self.n].copy()


class Sim:
    """Torque-driven MuJoCo plant with command latency and sensor noise."""

    def __init__(self, cfg: dict, params: PlantParams | None = None):
        self.cfg = cfg
        self.n = cfg["model"]["n_joints"]
        self.model = _load_model(cfg)
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        rate = cfg["control"]["rate_hz"]
        if abs(1.0 / rate - self.dt) > 1e-9:
            raise ValueError(f"control rate {rate} Hz does not match model timestep {self.dt}")
        # Turn the Menagerie position actuators into pure torque motors.
        n = self.n
        self.model.actuator_gaintype[:n] = mujoco.mjtGain.mjGAIN_FIXED
        self.model.actuator_biastype[:n] = mujoco.mjtBias.mjBIAS_NONE
        self.model.actuator_gainprm[:n, :] = 0.0
        self.model.actuator_gainprm[:n, 0] = 1.0
        self.model.actuator_biasprm[:n, :] = 0.0
        self.model.actuator_ctrllimited[:n] = 0
        self.model.actuator_forcelimited[:n] = 0
        self.q_lo = self.model.jnt_range[:n, 0].copy()
        self.q_hi = self.model.jnt_range[:n, 1].copy()
        self.home = self.model.key_qpos[0][:n].copy()
        self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, cfg["model"]["ee_site"])
        self.controller = Controller(cfg)
        self.params = params or nominal_params(cfg)
        self.set_params(self.params)
        self._rng = np.random.default_rng(0)
        self._meas: tuple[np.ndarray, np.ndarray] | None = None
        self.reset(0)

    # ---- parameters -------------------------------------------------------------
    def set_params(self, p: PlantParams) -> None:
        n = self.n
        self.params = p
        self.model.dof_damping[:n] = p.damping
        self.model.dof_frictionloss[:n] = p.frictionloss
        self.model.dof_armature[:n] = p.armature

    # ---- episode control --------------------------------------------------------
    def reset(self, seed: int = 0) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[: self.n] = self.home
        mujoco.mj_forward(self.model, self.data)
        self._rng = np.random.default_rng(seed)
        self._delay = deque([np.zeros(self.n) for _ in range(self.params.latency_steps)])
        self._meas = None
        self.step_count = 0
        self.last_tau_applied = np.zeros(self.n)

    @property
    def time(self) -> float:
        return self.step_count * self.dt

    # ---- sensing / actuation ------------------------------------------------------
    def true_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos[: self.n].copy(), self.data.qvel[: self.n].copy()

    def sense(self) -> tuple[np.ndarray, np.ndarray]:
        q, dq = self.true_state()
        p = self.params
        if p.q_noise_std > 0:
            q = q + self._rng.normal(0.0, p.q_noise_std, self.n)
        if p.dq_noise_std > 0:
            dq = dq + self._rng.normal(0.0, p.dq_noise_std, self.n)
        self._meas = (q, dq)
        return q, dq

    def plant_step(self, tau_cmd: np.ndarray) -> np.ndarray:
        """Apply a commanded torque (through the latency line) and advance one step."""
        if self._delay:
            self._delay.append(np.asarray(tau_cmd, float).copy())
            tau = self._delay.popleft()
        else:
            tau = np.asarray(tau_cmd, float)
        self.data.ctrl[: self.n] = tau
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        self.last_tau_applied = tau
        return tau

    def actuate(self, q_des: np.ndarray) -> np.ndarray:
        """Run the joint controller on the latest measurement and step the plant."""
        q, dq = self._meas if self._meas is not None else self.sense()
        tau_cmd = self.controller.compute(q, dq, q_des)
        self.plant_step(tau_cmd)
        self._meas = None
        return tau_cmd

    def ee_pos(self) -> np.ndarray:
        """True end-effector position of the plant."""
        return self.data.site_xpos[self.ee_id].copy()

    # ---- batch rollout used for data collection and system identification ----------
    def rollout(self, setpoints: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
        T = len(setpoints)
        n = self.n
        out = {k: np.zeros((T, n)) for k in ("q", "dq", "tau", "cmd")}
        out["ee"] = np.zeros((T, 3))
        out["t"] = np.arange(T) * self.dt
        self.reset(seed)
        for k in range(T):
            q, dq = self.sense()
            tau = self.actuate(setpoints[k])
            out["q"][k], out["dq"][k], out["tau"][k], out["cmd"][k] = q, dq, tau, setpoints[k]
            out["ee"][k] = self.ee_pos()
        return out
