"""Convert raw logs (CSV, rosbag2) into schema-conformant Parquet, with validation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import FRAME, N_JOINTS, raw_columns, schema_columns
from .validators import validate_or_raise


def raw_csv_to_df(
    path: Path,
    episode_id: str,
    robot_id: str,
    config_hash: str,
    degrees: bool = False,
    n: int = N_JOINTS,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in raw_columns(n) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing raw columns {missing}")
    df = df[raw_columns(n)].copy()
    if degrees:  # explicit unit conversion requested by the caller
        for s in ("q", "dq", "cmd"):
            for j in range(n):
                df[f"{s}_{j}"] = np.deg2rad(df[f"{s}_{j}"])
    df["episode_id"] = episode_id
    df["robot_id"] = robot_id
    df["config_hash"] = config_hash
    df["frame"] = FRAME
    return df[schema_columns(n)]


def ingest_csv(
    csv_path: Path,
    out_dir: Path,
    robot_id: str,
    config_hash: str,
    expected_rate_hz: float,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    degrees: bool = False,
) -> Path:
    """CSV -> validated Parquet. Raises ValidationError if the log is bad (nothing is written)."""
    csv_path = Path(csv_path)
    df = raw_csv_to_df(csv_path, csv_path.stem, robot_id, config_hash, degrees=degrees)
    validate_or_raise(df, expected_rate_hz, q_lo, q_hi)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{csv_path.stem}.parquet"
    df.to_parquet(out, index=False)
    return out


def rosbag_to_csv(bag_dir: str, out_csv: str, n: int = N_JOINTS) -> Path:
    """Convert a rosbag2 recorded from /joint_states + /joint_cmd into a raw CSV.

    Needs a sourced ROS2 environment (rosbag2_py, rclpy). One row per /joint_states message,
    paired with the most recent /joint_cmd. Timestamps come from the message header (sim time).
    """
    import rosbag2_py  # type: ignore
    from rclpy.serialization import deserialize_message  # type: ignore
    from sensor_msgs.msg import JointState  # type: ignore

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id=""),
        rosbag2_py.ConverterOptions("", ""),
    )
    cmd = (np.zeros(n), np.zeros(n))  # (setpoint, tau)
    rows = []
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        if topic == "/joint_cmd":
            m = deserialize_message(raw, JointState)
            cmd = (np.asarray(m.position), np.asarray(m.effort))
        elif topic == "/joint_states":
            m = deserialize_message(raw, JointState)
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            rows.append([t, *m.position, *m.velocity, *cmd[1], *cmd[0]])
    pd.DataFrame(rows, columns=raw_columns(n)).to_csv(out_csv, index=False)
    return Path(out_csv)
