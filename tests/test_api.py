"""API tests on a tiny synthetic bundle; no real data or real artifact needed."""
import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
from conftest import make_traj, write_txt
from fastapi.testclient import TestClient

import aegisml
from aegisml.bundle import save_bundle
from aegisml.data.load import load_trajectories
from aegisml.features import FeatureConfig, build_features, feature_columns
from aegisml.labels import add_train_rul
from aegisml.models import make_model
from aegisml.serving import inference
from aegisml.serving.api import DISCLAIMER, app

ROOT = Path(__file__).resolve().parents[1]
CFG = FeatureConfig(sensors=["sensor_2", "sensor_3", "sensor_4"])  # default lags / windows (5, 10, 20)
TRAIN_LENGTHS, DEMO_LENGTHS, DEMO_RUL = [90, 100, 85], [30, 12], [50, 70]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """Synthetic raw files + a Ridge bundle with metadata.json and input_ranges.json."""
    raw = tmp_path_factory.mktemp("raw")
    write_txt(make_traj(TRAIN_LENGTHS, seed=0), raw / "train_FD001.txt")
    write_txt(make_traj(DEMO_LENGTHS, seed=1), raw / "test_FD001.txt")
    (raw / "RUL_FD001.txt").write_text("".join(f"{r} \n" for r in DEMO_RUL))

    train = load_trajectories(raw / "train_FD001.txt")
    frame = build_features(add_train_rul(train), CFG)
    feats = feature_columns(frame)
    model = make_model("ridge", seed=0).fit(frame[feats], frame["rul"])
    art = tmp_path_factory.mktemp("artifacts") / "FD001_ridge_none_test"
    meta = {
        "subset": "FD001", "model": "ridge", "cap": None, "seed": 0, "features": feats,
        "feature_config": CFG.to_dict(),
        "split": {"scheme": "synthetic test bundle", "train_engines": [1, 2, 3]},
        "trained_at": "2026-01-01T00:00:00+00:00",
        "cv": {"n_splits": 2, "candidate_row": {"candidate": "ridge_none", "trunc_rmse_mean": 1.5,
                                                "trunc_rmse_std": 0.5, "n_folds": 2}},
        "selection": {"selected": "lightgbm_none"}, "candidate": "ridge_none", "selected_by_rule": False,
    }
    save_bundle(model, art, meta)

    spec = importlib.util.spec_from_file_location("export_input_ranges",
                                                  ROOT / "scripts" / "export_input_ranges.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.main(["--artifact", str(art), "--data-dir", str(raw)])
    return {"art": art, "raw": raw, "train": train, "feats": feats}


@pytest.fixture
def client(env, monkeypatch):
    monkeypatch.setenv("AEGISML_ARTIFACT", str(env["art"]))
    monkeypatch.setenv("AEGISML_DATA_DIR", str(env["raw"]))
    with TestClient(app) as c:
        yield c


def rows_of(train, unit_id, n=None):
    df = train[train["unit_id"] == unit_id].drop(columns="unit_id")
    rows = df.to_dict(orient="records")[:n]
    for r in rows:
        r["cycle"] = int(r["cycle"])
    return rows


def predict(client, rows):
    return client.post("/predict/rul", json={"history": rows})


# --- metadata endpoints -----------------------------------------------------------------------
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": aegisml.__version__, "model_loaded": True}


def test_model_info(client, env):
    r = client.get("/model/info")
    assert r.status_code == 200
    info = r.json()
    assert set(info) == {"model_id", "model_name", "cap", "trained_at", "feature_version", "n_features",
                         "sensors", "validation_metrics", "serving_note"}
    assert info["model_id"] == "FD001_ridge_none_test"
    assert info["model_name"] == "ridge" and info["cap"] is None
    assert info["n_features"] == len(env["feats"])
    assert info["sensors"] == CFG.sensors and info["feature_version"] == CFG.version
    assert info["validation_metrics"]["trunc_rmse_mean"] == 1.5
    assert "post-hoc" in info["serving_note"] and "lightgbm_none" in info["serving_note"]


def test_input_ranges_written(env):
    ranges = json.loads((env["art"] / "input_ranges.json").read_text())
    assert ranges["n_engines"] == 3
    assert set(ranges["columns"]) == set(inference.RANGE_COLUMNS)
    assert ranges["columns"]["sensor_2"]["max"] == env["train"]["sensor_2"].max()


# --- /predict/rul ------------------------------------------------------------------------------
def test_predict_happy_path(client, env):
    rows = rows_of(env["train"], 2)
    r = predict(client, rows)
    assert r.status_code == 200
    body = r.json()
    assert body["cycles_used"] == 100 and body["last_cycle"] == 100
    assert body["model_id"] == "FD001_ridge_none_test"
    assert body["warnings"] == []
    assert body["predicted_rul"] >= 0
    assert body["disclaimer"] == DISCLAIMER
    # Row order in the request does not matter.
    shuffled = predict(client, rows[::-1]).json()
    assert shuffled["predicted_rul"] == pytest.approx(body["predicted_rul"])


def test_short_history_and_early_life_warnings(client, env):
    body = predict(client, rows_of(env["train"], 1, n=10)).json()
    assert body["cycles_used"] == 10
    assert "short history: 10 cycles < 20 (rolling features partly undefined)" in body["warnings"]
    assert ("early in engine life: 10 cycles observed; on the FD001 test set the largest over-estimates "
            "came from engines observed for under 80 cycles (see reports/FD001_test_results.md)"
            ) in body["warnings"]


def test_early_life_warning_without_short_history(client, env):
    w = predict(client, rows_of(env["train"], 1, n=50)).json()["warnings"]
    assert not any(x.startswith("short history") for x in w)
    assert any(x.startswith("early in engine life: 50 cycles observed") for x in w)


def test_out_of_range_warning(client, env):
    rows = rows_of(env["train"], 2)
    rows[40]["sensor_2"] = float(env["train"]["sensor_2"].max()) + 100.0
    w = predict(client, rows).json()["warnings"]
    assert w == ["out of training range: sensor_2"]


def _drop_sensor_5(rows):
    del rows[0]["sensor_5"]
    return {"history": rows}


def _dup_cycle(rows):
    rows[1]["cycle"] = rows[0]["cycle"]
    return {"history": rows}


def _extra_field(rows):
    rows[0]["sensor_22"] = 1.0
    return {"history": rows}


@pytest.mark.parametrize("make_body", [
    _drop_sensor_5, _dup_cycle, _extra_field,
    lambda rows: {"history": []},
    lambda rows: {},
    lambda rows: {"history": rows * 50},  # > 1000 rows
    lambda rows: {"history": [{**rows[0], "sensor_2": "abc"}]},
    lambda rows: {"history": [{**rows[0], "cycle": 1.5}]},
], ids=["missing_column", "duplicate_cycles", "extra_field", "empty_history", "no_history",
        "too_many_rows", "string_value", "float_cycle"])
def test_invalid_bodies_return_422(client, env, make_body):
    r = client.post("/predict/rul", json=make_body(rows_of(env["train"], 1, n=25)))
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_value_returns_422(client, env, bad):
    rows = rows_of(env["train"], 1, n=25)
    text = json.dumps({"history": rows}).replace(json.dumps(rows[3]["sensor_7"]), bad, 1)
    assert bad in text
    r = client.post("/predict/rul", content=text, headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text


# --- demo engines ------------------------------------------------------------------------------
def test_engines_list(client):
    assert client.get("/engines").json() == [
        {"unit_id": 1, "n_cycles": 30, "last_cycle": 30},
        {"unit_id": 2, "n_cycles": 12, "last_cycle": 12},
    ]


@pytest.mark.parametrize("path", ["/engines/999/history", "/engines/999/predictions", "/engines/0/history"])
def test_unknown_engine_404(client, path):
    assert client.get(path).status_code == 404


def test_engine_history(client):
    body = client.get("/engines/2/history").json()
    assert body["unit_id"] == 2 and len(body["rows"]) == 12
    assert list(body["rows"][0]) == inference.INPUT_COLUMNS
    assert [r["cycle"] for r in body["rows"]] == list(range(1, 13))


@pytest.mark.parametrize("unit_id", [1, 2])
def test_predictions_match_predict_rul(client, unit_id):
    rows = client.get(f"/engines/{unit_id}/history").json()["rows"]
    body = client.get(f"/engines/{unit_id}/predictions").json()
    assert body["benchmark_terminal_rul"] == DEMO_RUL[unit_id - 1]
    assert body["disclaimer"] == DISCLAIMER
    pts = body["points"]
    assert [p["cycle"] for p in pts] == [r["cycle"] for r in rows]  # one point per cycle
    full = predict(client, rows).json()
    assert pts[-1]["predicted_rul"] == pytest.approx(full["predicted_rul"], rel=1e-9, abs=1e-9)
    # Each point uses only history up to that cycle: equals /predict/rul on the prefix.
    k = len(rows) // 2
    prefix = predict(client, rows[:k]).json()
    assert pts[k - 1]["predicted_rul"] == pytest.approx(prefix["predicted_rul"], rel=1e-9, abs=1e-9)


# --- inference module --------------------------------------------------------------------------
def test_feature_mismatch_is_rejected(env):
    bundle = inference.load_bundle(env["art"])
    bad = dataclasses.replace(bundle, features=bundle.features[::-1])
    rows = env["train"][env["train"]["unit_id"] == 1].drop(columns="unit_id")
    with pytest.raises(RuntimeError, match="feature mismatch"):
        inference.predict_history(bad, rows)


def test_inference_rejects_duplicate_cycles(env):
    bundle = inference.load_bundle(env["art"])
    rows = env["train"][env["train"]["unit_id"] == 1].drop(columns="unit_id").head(5)
    rows.iloc[1, rows.columns.get_loc("cycle")] = 1
    with pytest.raises(inference.InputError, match="duplicate cycles"):
        inference.predict_history(bundle, rows)
