"""Excitation trajectories (joint setpoints) for system identification.

Kinds: multisine, chirp, steps (smooth random waypoints). Amplitudes are limited by a
velocity budget and by the joint limits so the arm never hits a hard stop.
"""
from __future__ import annotations

import numpy as np

V_MAX = 1.5  # rad/s budget used to cap amplitude at high frequency


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _ramp(t: np.ndarray, t_in: float = 0.5) -> np.ndarray:
    return _smoothstep(t / t_in)


def make_trajectory(
    kind: str,
    rng: np.random.Generator,
    q_home: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    duration_s: float,
    rate_hz: float,
    margin: float = 0.15,
) -> np.ndarray:
    n = len(q_home)
    T = int(duration_s * rate_hz)
    t = np.arange(T) / rate_hz
    offset = np.zeros((T, n))
    if kind == "multisine":
        for j in range(n):
            freqs = rng.uniform(0.15, 1.8, 4)
            phases = rng.uniform(0, 2 * np.pi, 4)
            amps = np.minimum(0.25 / (1 + freqs), V_MAX / (2 * np.pi * freqs)) * rng.uniform(0.6, 1.0, 4)
            offset[:, j] = sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in zip(amps, freqs, phases))
    elif kind == "chirp":
        f0, f1 = 0.1, rng.uniform(1.5, 2.2)
        k = (f1 - f0) / duration_s
        phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
        f_inst = f0 + k * t
        for j in range(n):
            amp = np.minimum(0.3, V_MAX / (2 * np.pi * f_inst)) * rng.uniform(0.6, 1.0)
            offset[:, j] = amp * np.sin(phase + rng.uniform(0, 2 * np.pi))
    elif kind == "steps":
        for j in range(n):
            n_way = int(duration_s / 1.0) + 1
            way = rng.uniform(-0.3, 0.3, n_way)
            way_t = np.linspace(0, duration_s, n_way)
            trans = 0.4
            sig = np.full(T, way[0])
            for i in range(1, n_way):
                a = _smoothstep((t - (way_t[i] - trans)) / trans)
                sig = sig + (way[i] - way[i - 1]) * a
            offset[:, j] = sig
    else:
        raise ValueError(f"unknown excitation kind {kind!r}")
    sp = q_home + offset * _ramp(t)[:, None]
    return np.clip(sp, q_lo + margin, q_hi - margin)
