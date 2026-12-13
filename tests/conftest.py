import numpy as np
import pandas as pd
import pytest

from armsimid.config import load_robot_cfg
from armsimid.data.schema import FRAME, N_JOINTS, schema_columns

RATE = 500.0


@pytest.fixture(scope="session")
def cfg():
    return load_robot_cfg()


@pytest.fixture
def limits():
    return np.full(N_JOINTS, -2.8), np.full(N_JOINTS, 2.8)


@pytest.fixture
def clean_df():
    """A synthetic but self-consistent log: dq = d(q)/dt."""
    t = np.arange(1000) / RATE
    q = 0.3 * np.sin(2 * np.pi * 0.5 * t)[:, None] * np.linspace(0.5, 1.0, N_JOINTS)[None, :]
    dq = np.gradient(q, t, axis=0)
    data = {"timestamp": t}
    for j in range(N_JOINTS):
        data[f"q_{j}"], data[f"dq_{j}"] = q[:, j], dq[:, j]
        data[f"tau_{j}"], data[f"cmd_{j}"] = np.zeros_like(t), q[:, j]
    df = pd.DataFrame(data)
    df["episode_id"], df["robot_id"], df["config_hash"], df["frame"] = "ep0", "r", "abc", FRAME
    return df[schema_columns()]
