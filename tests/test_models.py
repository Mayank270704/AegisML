import numpy as np
import pytest
from conftest import make_traj

from aegisml.features import FeatureConfig, build_features, feature_columns
from aegisml.labels import add_train_rul
from aegisml.models import MODEL_NAMES, make_model
from aegisml.splits import assign_partition, check_partitions_disjoint, sample_cut_rows

CFG = FeatureConfig(sensors=["sensor_2", "sensor_3", "sensor_4"], lags=(1, 2), windows=(3, 5))


@pytest.fixture
def frame():
    df = assign_partition(add_train_rul(make_traj([30, 25, 20, 28])), [1, 2, 3], [4])
    return build_features(df, CFG)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_fits_and_predicts_with_nan_lags(frame, name):
    feats = feature_columns(frame)
    tr, va = frame[frame["partition"] == "train"], frame[frame["partition"] == "val"]
    assert tr[feats].isna().any().any()  # first cycles of each engine have NaN lags
    model = make_model(name, seed=0)
    model.fit(tr[feats], tr["rul"])
    pred = model.predict(va[feats])
    assert pred.shape == (len(va),)
    assert np.isfinite(pred).all()
    assert (np.clip(pred, 0, None) >= 0).all()


def test_make_model_rejects_unknown_name():
    with pytest.raises(ValueError):
        make_model("xgboost")


def test_make_model_returns_fresh_instances():
    assert make_model("ridge") is not make_model("ridge")


def test_partition_check_passes_on_disjoint(frame):
    tr, va = check_partitions_disjoint(frame)
    assert tr.tolist() == [1, 2, 3] and va.tolist() == [4]


def test_partition_check_fires_on_shared_engine(frame):
    bad = frame.copy()
    bad.loc[(bad["unit_id"] == 1) & (bad["cycle"] > 20), "partition"] = "val"
    with pytest.raises(ValueError, match="both partitions"):
        check_partitions_disjoint(bad)


def test_partition_check_rejects_empty_partition(frame):
    with pytest.raises(ValueError):
        check_partitions_disjoint(frame.assign(partition="train"))


def test_cut_rows_are_seeded_and_per_engine(frame):
    va = frame.reset_index(drop=True)
    a, b = sample_cut_rows(va, 5, seed=3), sample_cut_rows(va, 5, seed=3)
    assert (a == b).all()
    assert va.loc[a].groupby("unit_id").size().eq(5).all()
    assert len(np.unique(a)) == len(a)
    assert not (sample_cut_rows(va, 5, seed=4) == a).all()
