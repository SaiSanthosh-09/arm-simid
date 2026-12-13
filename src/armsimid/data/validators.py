"""Automated checks every log must pass before it is used for identification."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import FRAME, N_JOINTS, schema_columns, signal_columns


class ValidationError(Exception):
    def __init__(self, issues: list[str]):
        self.issues = issues
        super().__init__("; ".join(issues))


def validate_df(
    df: pd.DataFrame,
    expected_rate_hz: float,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    n: int = N_JOINTS,
    rate_tol: float = 0.02,
    max_gap_factor: float = 2.5,
    limit_tol: float = 0.05,
) -> list[str]:
    """Return a list of human-readable problems (empty list = log is clean)."""
    issues: list[str] = []

    missing = [c for c in schema_columns(n) if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if len(df) < 10:
        return [f"too few samples ({len(df)})"]

    # frame / metadata
    if set(df["frame"].unique()) != {FRAME}:
        issues.append(f"frame label must be '{FRAME}', got {sorted(df['frame'].unique())}")
    if df["episode_id"].nunique() != 1:
        issues.append("a log file must contain exactly one episode_id")
    if df["robot_id"].isna().any() or df["config_hash"].isna().any():
        issues.append("robot_id / config_hash must not be empty")

    sig = df[signal_columns(n) + ["timestamp"]].to_numpy(dtype=float)
    if not np.isfinite(sig).all():
        bad = int((~np.isfinite(sig)).sum())
        issues.append(f"{bad} NaN/Inf values")
        return issues  # remaining numeric checks are meaningless

    # timestamps
    t = df["timestamp"].to_numpy(dtype=float)
    dt = np.diff(t)
    if (dt <= 0).any():
        issues.append(f"timestamps not strictly increasing ({int((dt <= 0).sum())} violations)")
    else:
        rate = 1.0 / float(np.median(dt))
        if abs(rate - expected_rate_hz) / expected_rate_hz > rate_tol:
            issues.append(f"sample rate {rate:.1f} Hz differs from expected {expected_rate_hz:.1f} Hz")
        if dt.max() > max_gap_factor / expected_rate_hz:
            issues.append(f"gap of {dt.max() * 1e3:.2f} ms in timestamps (dropped samples?)")

    # units: radians vs degrees
    q = df[[f"q_{j}" for j in range(n)]].to_numpy(dtype=float)
    if np.abs(q).max() > 2 * np.pi + 1.0:
        issues.append(f"|q| up to {np.abs(q).max():.1f}: looks like degrees, expected radians")

    # joint limits
    below = (q < q_lo - limit_tol).any(axis=0)
    above = (q > q_hi + limit_tol).any(axis=0)
    if below.any() or above.any():
        joints = sorted(set(np.where(below | above)[0].tolist()))
        issues.append(f"joint limit violations on joints {joints}")

    # velocity consistency: dq should roughly agree with d(q)/dt (catches unit/column mixups)
    if not issues:
        dq_num = np.gradient(q, t, axis=0)
        dq = df[[f"dq_{j}" for j in range(n)]].to_numpy(dtype=float)
        scale = max(np.abs(dq_num).max(), 1e-6)
        if np.abs(dq - dq_num).max() > 0.5 * scale + 0.5:
            issues.append("dq is inconsistent with the derivative of q (units or column mix-up?)")
    return issues


def validate_or_raise(*args, **kwargs) -> None:
    issues = validate_df(*args, **kwargs)
    if issues:
        raise ValidationError(issues)
