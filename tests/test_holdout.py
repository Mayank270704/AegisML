import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import make_traj

from aegisml.bundle import candidate_name, load_bundle, parse_candidate, save_bundle
from aegisml.features import FeatureConfig, build_features, feature_columns
from aegisml.holdout import worst_engines
from aegisml.labels import add_train_rul
from aegisml.models import make_model

CFG = FeatureConfig(sensors=["sensor_2", "sensor_3"], lags=(1,), windows=(3,))
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "final_test_eval.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("final_test_eval", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def setup(tmp_path):
    """Two tiny bundles (ridge_none, mean_none), a synthetic test CSV and a roles file."""
    train = build_features(add_train_rul(make_traj([20, 18, 15])), CFG)
    feats = feature_columns(train)
    dirs = []
    for name in ("ridge", "mean"):
        model = make_model(name, seed=0).fit(train[feats], train["rul"])
        meta = {"subset": "FD001", "model": name, "cap": None, "seed": 0, "features": feats,
                "selection": {"selected": "ridge_none"}}
        dirs.append(save_bundle(model, tmp_path / f"FD001_{name}_none_cv", meta))
    test = build_features(make_traj([9, 12, 7, 10], seed=5), CFG).groupby("unit_id").tail(1)
    test = test.assign(rul=[30, 5, 80, 140]).reset_index(drop=True)
    test_csv = tmp_path / "test.csv"
    test.to_csv(test_csv, index=False)
    roles = tmp_path / "roles.json"
    roles.write_text(json.dumps({"headline": {"candidate": "ridge_none"},
                                 "serving": {"candidate": "mean_none"}}))
    reports = tmp_path / "reports"
    argv = ["--artifact", *map(str, dirs), "--test-csv", str(test_csv),
            "--reports-dir", str(reports), "--roles", str(roles)]
    return argv, reports, roles


def test_multi_artifact_run_writes_reports_and_log(setup, capsys):
    argv, reports, _ = setup
    mod = _load_script()
    mod.main(argv + ["--confirm"])
    res = pd.read_csv(reports / "FD001_test_results.csv")
    assert res["candidate"].tolist() == ["ridge_none", "mean_none"]
    assert res["n"].tolist() == [4, 4]
    assert res["role"].tolist() == ["headline (pre-registered rule)", "serving (post-hoc)"]
    assert np.isfinite(res[["mae", "rmse", "r2", "nasa_sum", "nasa_mean"]].to_numpy()).all()
    bands = pd.read_csv(reports / "FD001_test_bands.csv")
    assert bands.groupby("candidate")["n"].sum().eq(4).all()  # every engine in exactly one band
    md = (reports / "FD001_test_results.md").read_text()
    assert "headline (pre-registered rule)" in md and "serving (post-hoc)" in md
    assert "worst test engines" in md and "51-125 RMSE (n=1)" in md
    for c in ("ridge_none", "mean_none"):
        assert (reports / "figures" / f"FD001_test_scatter_{c}.png").stat().st_size > 0
    log = json.loads((reports / "test_runs.json").read_text())
    assert len(log) == 1 and len(log[0]["results"]) == 2
    assert "WARNING" not in capsys.readouterr().out

    mod.main(argv + ["--confirm"])  # second run: warned and logged again
    assert "WARNING: the test set has already been evaluated 1 time(s)" in capsys.readouterr().out
    assert len(json.loads((reports / "test_runs.json").read_text())) == 2


def test_refuses_without_confirm(setup):
    argv, reports, _ = setup
    with pytest.raises(SystemExit, match="Refusing"):
        _load_script().main(argv)
    assert not reports.exists()


def test_feature_mismatch_stops_before_evaluating(setup, tmp_path):
    argv, reports, _ = setup
    test_csv = Path(argv[argv.index("--test-csv") + 1])
    pd.read_csv(test_csv).assign(extra_feature=1.0).to_csv(test_csv, index=False)
    with pytest.raises(SystemExit, match="feature mismatch"):
        _load_script().main(argv + ["--confirm"])
    assert not (reports / "test_runs.json").exists()


def test_headline_must_be_the_rule_pick(setup):
    argv, reports, roles = setup
    roles.write_text(json.dumps({"headline": {"candidate": "mean_none"}}))
    with pytest.raises(SystemExit, match="rule picked ridge_none"):
        _load_script().main(argv + ["--confirm"])
    assert not (reports / "test_runs.json").exists()


def test_worst_engines_sorted_by_abs_error():
    preds = pd.DataFrame({"candidate": "m", "unit_id": [1, 2, 3, 4],
                          "y_true": [10.0, 10, 10, 10], "y_pred": [12.0, -0, 25, 1]})
    preds["error"] = preds["y_pred"] - preds["y_true"]
    w = worst_engines(preds, "m", k=3)
    assert w["unit_id"].tolist() == [3, 2, 4]


def test_parse_candidate_and_names():
    assert parse_candidate("random_forest_none") == ("random_forest", None)
    assert parse_candidate("lightgbm_125") == ("lightgbm", 125)
    assert candidate_name({"model": "ridge", "cap": None}) == "ridge_none"
    for bad in ("xgb_none", "ridge_0", "ridge_abc"):
        with pytest.raises(ValueError):
            parse_candidate(bad)


def test_save_bundle_refuses_overwrite(tmp_path):
    model = make_model("mean").fit(np.zeros((3, 1)), [1, 2, 3])
    save_bundle(model, tmp_path / "b", {"model": "mean", "cap": None})
    with pytest.raises(FileExistsError):
        save_bundle(model, tmp_path / "b", {"model": "mean", "cap": None})
    _, meta = load_bundle(tmp_path / "b")
    assert meta["model"] == "mean"
