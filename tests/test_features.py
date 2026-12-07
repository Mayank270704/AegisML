import numpy as np
import pandas as pd
import pytest
from conftest import make_traj

from aegisml.data.load import SENSOR_COLS
from aegisml.features import FeatureConfig, build_features, feature_columns, select_sensors
from aegisml.labels import add_train_rul
from aegisml.splits import assign_partition, split_engines

CFG = FeatureConfig(sensors=["sensor_2", "sensor_3"], lags=(1, 2), windows=(3, 5))


def test_split_is_engine_disjoint_and_reproducible():
    ids = np.arange(1, 101)
    tr, va = split_engines(ids, 0.2, seed=7)
    assert len(va) == 20 and len(tr) == 80
    assert not set(tr) & set(va)
    assert set(tr) | set(va) == set(ids)
    tr2, va2 = split_engines(ids, 0.2, seed=7)
    assert (tr == tr2).all() and (va == va2).all()


def test_assign_partition_rejects_overlap():
    df = make_traj([3, 3])
    with pytest.raises(ValueError):
        assign_partition(df, [1, 2], [2])


def test_features_do_not_use_future_rows():
    df = make_traj([30, 25])
    base = build_features(df, CFG)
    # Change everything after cycle 15 of engine 1; features up to cycle 15 must not move.
    changed = df.copy()
    mask = (changed["unit_id"] == 1) & (changed["cycle"] > 15)
    changed.loc[mask, SENSOR_COLS] += 1000.0
    after = build_features(changed, CFG)
    sel = (base["unit_id"] == 1) & (base["cycle"] <= 15)
    pd.testing.assert_frame_equal(base[sel], after[sel])


def test_lags_do_not_cross_engines():
    df = make_traj([5, 5])
    f = build_features(df, CFG)
    first_of_2 = f[(f["unit_id"] == 2) & (f["cycle"] == 1)].iloc[0]
    assert np.isnan(first_of_2["sensor_2_lag1"])
    assert np.isnan(first_of_2["sensor_2_diff1"])


def test_rolling_mean_matches_manual():
    df = make_traj([6])
    f = build_features(df, CFG)
    expected = df["sensor_2"].iloc[3:6].mean()
    assert f.loc[f["cycle"] == 6, "sensor_2_mean3"].iloc[0] == pytest.approx(expected)


def test_sensor_selection_drops_constant_columns():
    df = make_traj([10, 10])
    df["sensor_1"] = 518.67
    df["sensor_6"] = np.where(df["cycle"] % 2 == 0, 21.60, 21.61)
    kept = select_sensors(df)
    assert "sensor_1" not in kept and "sensor_6" not in kept
    assert "sensor_2" in kept


def test_feature_columns_exclude_target_and_ids():
    df = assign_partition(add_train_rul(make_traj([8, 8])), [1], [2])
    f = build_features(df, CFG)
    cols = feature_columns(f)
    assert {"unit_id", "cycle", "rul", "partition"}.isdisjoint(cols)
    assert "age_cycle" in cols and len(f) == len(df)
