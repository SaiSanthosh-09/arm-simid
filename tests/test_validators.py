import numpy as np
import pytest

from armsimid.data.validators import ValidationError, validate_df, validate_or_raise

RATE = 500.0


def check(df, limits):
    return validate_df(df, RATE, *limits)


def test_clean_log_passes(clean_df, limits):
    assert check(clean_df, limits) == []


def test_non_monotonic_timestamps(clean_df, limits):
    clean_df.loc[500, "timestamp"] = clean_df.loc[498, "timestamp"]
    assert any("not strictly increasing" in i for i in check(clean_df, limits))


def test_wrong_sample_rate(clean_df, limits):
    clean_df["timestamp"] = clean_df["timestamp"] * 2  # looks like 250 Hz
    assert any("sample rate" in i for i in check(clean_df, limits))


def test_dropped_samples_gap(clean_df, limits):
    df = clean_df.drop(index=range(300, 310)).reset_index(drop=True)
    assert any("gap" in i for i in check(df, limits))


def test_nan_detected(clean_df, limits):
    clean_df.loc[10, "q_3"] = np.nan
    assert any("NaN" in i for i in check(clean_df, limits))


def test_degrees_instead_of_radians(clean_df, limits):
    for j in range(7):
        clean_df[f"q_{j}"] = np.rad2deg(clean_df[f"q_{j}"]) * 5
    assert any("degrees" in i for i in check(clean_df, limits))


def test_joint_limit_violation(clean_df, limits):
    clean_df.loc[100:120, "q_2"] = 3.5
    assert any("joint limit" in i for i in check(clean_df, limits))


def test_wrong_frame_label(clean_df, limits):
    clean_df["frame"] = "cartesian_m"
    assert any("frame" in i for i in check(clean_df, limits))


def test_missing_column(clean_df, limits):
    assert any("missing columns" in i for i in check(clean_df.drop(columns=["tau_4"]), limits))


def test_velocity_inconsistent_with_position(clean_df, limits):
    clean_df["dq_1"] = clean_df["dq_1"] * 50
    assert any("dq is inconsistent" in i for i in check(clean_df, limits))


def test_raise_variant(clean_df, limits):
    clean_df.loc[5, "q_0"] = np.inf
    with pytest.raises(ValidationError):
        validate_or_raise(clean_df, RATE, *limits)
