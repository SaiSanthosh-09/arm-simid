import numpy as np
import pandas as pd
import pytest

from armsimid.bench.jitter import stats_table
from armsimid.data.ingest import ingest_csv
from armsimid.data.schema import raw_columns
from armsimid.data.validators import ValidationError


def write_raw(path, df):
    df[raw_columns()].to_csv(path, index=False)


def test_ingest_roundtrip_and_rejects_bad_log(tmp_path, clean_df, limits):
    good = tmp_path / "good.csv"
    write_raw(good, clean_df)
    out = ingest_csv(good, tmp_path / "pq", "robot", "hash", 500.0, *limits)
    back = pd.read_parquet(out)
    assert list(back["episode_id"].unique()) == ["good"] and len(back) == len(clean_df)

    bad = clean_df.copy()
    bad.loc[7, "q_0"] = np.nan
    bad_path = tmp_path / "bad.csv"
    write_raw(bad_path, bad)
    with pytest.raises(ValidationError):
        ingest_csv(bad_path, tmp_path / "pq", "robot", "hash", 500.0, *limits)
    assert not (tmp_path / "pq" / "bad.parquet").exists()  # nothing written for a failed log


def test_degrees_flag_converts_units(tmp_path, clean_df, limits):
    deg = clean_df.copy()
    for s in ("q", "dq", "cmd"):
        for j in range(7):
            deg[f"{s}_{j}"] = np.rad2deg(deg[f"{s}_{j}"])
    p = tmp_path / "deg.csv"
    write_raw(p, deg)
    out = ingest_csv(p, tmp_path / "pq", "robot", "hash", 500.0, *limits, degrees=True)
    assert np.allclose(pd.read_parquet(out)["q_3"], clean_df["q_3"])


def test_jitter_stats():
    nominal = 2_000_000
    p = np.full(1000, nominal)
    p[500] = 6_000_000  # one 4 ms overrun
    t = stats_table({"x": pd.DataFrame({"period_ns": p})}, 500.0)
    assert t.loc[0, "max_abs_err_us"] == 4000.0
    assert t.loc[0, "missed_deadlines_pct"] == pytest.approx(0.1)
