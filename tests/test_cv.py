import math

import numpy as np
import pandas as pd
import pytest
from conftest import make_traj

from aegisml.features import FeatureConfig, build_fold_features, feature_columns
from aegisml.labels import add_train_rul
from aegisml.metrics import band_metrics
from aegisml.selection import select_candidate, summarize_folds
from aegisml.splits import engine_kfold

# ---------- engine_kfold ----------


def test_kfold_val_sets_cover_every_engine_once():
    ids = np.arange(1, 101)
    folds = engine_kfold(ids, 5, seed=42)
    vals = np.concatenate([v for _, v in folds])
    assert len(folds) == 5
    assert sorted(vals.tolist()) == ids.tolist()  # each engine validated exactly once
    assert all(len(v) == 20 for _, v in folds)


def test_kfold_train_and_val_disjoint_and_complete():
    ids = np.arange(1, 24)  # uneven: 23 engines into 5 folds
    for tr, va in engine_kfold(ids, 5, seed=1):
        assert not set(tr) & set(va)
        assert set(tr) | set(va) == set(ids)


def test_kfold_reproducible_and_seed_dependent():
    ids = np.repeat(np.arange(1, 51), 3)  # row-level IDs: duplicates collapse to engines
    a, b = engine_kfold(ids, 5, seed=7), engine_kfold(ids, 5, seed=7)
    assert all((ta == tb).all() and (va == vb).all() for (ta, va), (tb, vb) in zip(a, b))
    c = engine_kfold(ids, 5, seed=8)
    assert any(not np.array_equal(va, vc) for (_, va), (_, vc) in zip(a, c))


def test_kfold_rejects_bad_n_splits():
    with pytest.raises(ValueError):
        engine_kfold([1, 2, 3], 4)
    with pytest.raises(ValueError):
        engine_kfold([1, 2, 3], 1)


# ---------- per-fold sensor selection ----------


def test_fold_sensor_selection_sees_only_training_engines():
    df = add_train_rul(make_traj([12, 12, 12, 12]))
    # sensor_5 is constant on training engines 1-3 but varies on validation engine 4.
    df["sensor_5"] = 100.0
    m = df["unit_id"] == 4
    df.loc[m, "sensor_5"] = np.linspace(90, 110, m.sum())
    frame, cfg = build_fold_features(df, [1, 2, 3], [4])
    assert "sensor_5" not in cfg.sensors
    assert not any(c.startswith("sensor_5") for c in feature_columns(frame))
    assert "sensor_2" in cfg.sensors

    # The reverse: varying on training engines, constant on validation -> kept.
    frame2, cfg2 = build_fold_features(df, [4, 1], [2, 3])
    assert "sensor_5" in cfg2.sensors


def test_fold_features_refit_on_all_engines_and_keep_base_settings():
    df = add_train_rul(make_traj([10, 10]))
    base = FeatureConfig(lags=(1,), windows=(3,))
    frame, cfg = build_fold_features(df, [1, 2], [], base)
    assert (frame["partition"] == "train").all() and len(frame) == 20
    assert cfg.lags == (1,) and cfg.windows == (3,) and base.sensors == []


# ---------- band metrics ----------


def test_band_metrics_edges_and_signed_error():
    y = [0, 50, 51, 125, 126, 300]
    p = [10, 50, 41, 125, 136, 290]
    b = {r["band"]: r for r in band_metrics(y, p)}
    assert b["0-50"]["n"] == 2 and b["0-50"]["mean_signed_error"] == pytest.approx(5.0)
    assert b["51-125"]["n"] == 2 and b["51-125"]["mean_signed_error"] == pytest.approx(-5.0)
    assert b[">125"]["n"] == 2 and b[">125"]["rmse"] == pytest.approx(10.0)
    assert band_metrics([10], [10])[2]["n"] == 0 and math.isnan(band_metrics([10], [10])[2]["rmse"])


# ---------- selection rule ----------


def _summary(rows):
    cols = ["candidate", "trunc_rmse_mean", "trunc_rmse_std", "trunc_nasa_mean",
            "model_size_mb_mean", "train_time_s_mean"]
    s = pd.DataFrame(rows, columns=cols)
    s["model"], s["cap"], s["n_folds"] = s["candidate"], "none", 4  # sqrt(4) = 2
    return s


def test_selection_prefers_lower_nasa_within_one_se():
    # best rmse 30.0, std 2.0 -> SE 1.0 -> threshold 31.0
    s = _summary([
        ["a", 30.0, 2.0, 100.0, 1.0, 10.0],
        ["b", 30.9, 1.0, 60.0, 2.0, 20.0],   # contender, much lower NASA -> selected
        ["c", 31.2, 0.5, 10.0, 0.1, 1.0],    # outside 1 SE despite best NASA
    ])
    out = select_candidate(s)
    assert out["best_by_rmse"] == "a"
    assert out["rmse_threshold"] == pytest.approx(31.0)
    assert out["contenders"] == ["a", "b"]
    assert out["selected"] == "b"


def test_selection_nasa_tie_breaks_on_size_then_time():
    s = _summary([
        ["big", 30.0, 2.0, 50.0, 40.0, 100.0],
        ["small_slow", 30.5, 2.0, 50.4, 1.0, 30.0],  # within 1% of 50.0 -> tied
        ["small_fast", 30.6, 2.0, 50.2, 1.0, 5.0],   # tied, same size, faster -> selected
        ["far", 30.8, 2.0, 51.0, 0.01, 0.1],         # 2% worse NASA -> not tied
    ])
    out = select_candidate(s)
    assert out["nasa_tied"] == ["big", "small_slow", "small_fast"]
    assert out["selected"] == "small_fast"


def test_selection_single_contender_is_best():
    s = _summary([["a", 20.0, 0.4, 500.0, 9.0, 9.0], ["b", 25.0, 0.1, 1.0, 0.1, 0.1]])
    assert select_candidate(s)["selected"] == "a"


def test_summarize_folds_mean_std_and_sorting():
    folds = pd.DataFrame({
        "candidate": ["x", "x", "y", "y"], "model": ["x", "x", "y", "y"], "cap": "none",
        "trunc_rmse": [10.0, 12.0, 5.0, 7.0], "trunc_mae": 1.0, "trunc_nasa": 2.0,
        "all_rmse": 3.0, "train_time_s": 0.1, "model_size_mb": 0.2,
    })
    s = summarize_folds(folds)
    assert s["candidate"].tolist() == ["y", "x"]
    assert s.loc[0, "trunc_rmse_mean"] == pytest.approx(6.0)
    assert s.loc[0, "trunc_rmse_std"] == pytest.approx(math.sqrt(2))  # ddof=1
    assert s.loc[0, "n_folds"] == 2
