"""Standard log schema. Every log that enters the pipeline is converted to this."""
from __future__ import annotations

N_JOINTS = 7
FRAME = "joint_rad"  # joint-space, radians, rad/s, Nm

SIGNALS = ("q", "dq", "tau", "cmd")


def signal_columns(n: int = N_JOINTS) -> list[str]:
    return [f"{s}_{j}" for s in SIGNALS for j in range(n)]


def raw_columns(n: int = N_JOINTS) -> list[str]:
    """Columns a raw CSV from the robot / logger must contain."""
    return ["timestamp"] + signal_columns(n)


def schema_columns(n: int = N_JOINTS) -> list[str]:
    return ["timestamp"] + signal_columns(n) + ["episode_id", "robot_id", "config_hash", "frame"]
