"""Dashboard unit tests: review bands and the HTTP client with mocked responses (no server)."""
import json
import sys
from pathlib import Path
from unittest import mock

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.bands import BandPolicy, load_band_policy, review_band  # noqa: E402
from dashboard.client import (  # noqa: E402
    DEFAULT_BASE_URL, AegisClient, ApiResponseError, ApiUnavailableError, base_url_from_env,
)
from dashboard.upload import UploadError, parse_engine_csv  # noqa: E402

BASE = "http://api.test:8000"
DISCLAIMER = "Research prototype on simulated C-MAPSS data. Not for maintenance decisions."


# ---------- bands ----------

@pytest.mark.parametrize("rul, band", [
    (0, "urgent review"), (-3.0, "urgent review"), (29.9, "urgent review"),
    (30, "urgent review"), (30.0, "urgent review"),          # edge: exactly 30
    (30.0001, "investigate"), (74.9, "investigate"),
    (75, "investigate"), (75.0, "investigate"),              # edge: exactly 75
    (75.0001, "monitor"), (300, "monitor"),
])
def test_review_band_edges(rul, band):
    assert review_band(rul) == band


def test_review_band_custom_thresholds_and_bad_input():
    assert review_band(10, urgent=10, investigate=20) == "urgent review"
    assert review_band(20, urgent=10, investigate=20) == "investigate"
    assert review_band(20.5, urgent=10, investigate=20) == "monitor"
    with pytest.raises(ValueError):
        review_band(float("nan"))
    with pytest.raises(ValueError):
        review_band(50, urgent=75, investigate=30)


def test_band_policy_from_config_yaml():
    policy = load_band_policy()  # dashboard/config.yaml
    assert (policy.urgent, policy.investigate) == (30, 75)
    assert "not validated" in policy.label.lower()
    assert policy.band(30) == "urgent review" and policy.band(76) == "monitor"
    assert "prototype" in policy.describe().lower()


def test_band_policy_rejects_bad_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("review_bands:\n  urgent: 30\n")
    with pytest.raises(ValueError, match="investigate"):
        load_band_policy(p)
    with pytest.raises(ValueError):
        BandPolicy(urgent=80, investigate=75)


# ---------- client ----------

def _response(status: int, payload=None, text: str | None = None) -> requests.Response:
    r = requests.Response()
    r.status_code = status
    if text is not None:
        r._content = text.encode()
    else:
        r._content = json.dumps(payload).encode()
        r.headers["Content-Type"] = "application/json"
    return r


def _client(*responses, side_effect=None):
    session = mock.Mock(spec=requests.Session)
    session.request.side_effect = side_effect or list(responses)
    return AegisClient(BASE, timeout=2.5, session=session), session


HEALTH = {"status": "ok", "version": "0.1.0", "model_loaded": True}
INFO = {"model_id": "FD001_lightgbm_none_cv", "model_name": "lightgbm", "cap": None,
        "trained_at": "2026-01-01T00:00:00+00:00", "feature_version": "v1", "n_features": 3,
        "sensors": ["sensor_2", "sensor_3"], "validation_metrics": {"trunc_rmse_mean": 1.0},
        "serving_note": "note"}
ROW = {"cycle": 1, **{f"setting_{i}": 0.0 for i in range(1, 4)}, **{f"sensor_{i}": 1.0 for i in range(1, 22)}}
PREDS = {"unit_id": 1, "points": [{"cycle": 1, "predicted_rul": 120.5}, {"cycle": 2, "predicted_rul": 118.0}],
         "benchmark_terminal_rul": 112, "disclaimer": DISCLAIMER}
RUL = {"predicted_rul": 118.0, "model_id": "FD001_lightgbm_none_cv", "cycles_used": 2, "last_cycle": 2,
       "warnings": ["short history: 2 cycles < 20 (rolling features partly undefined)"], "disclaimer": DISCLAIMER}


def test_client_parses_each_endpoint():
    c, session = _client(
        _response(200, HEALTH), _response(200, INFO),
        _response(200, [{"unit_id": 1, "n_cycles": 31, "last_cycle": 31}]),
        _response(200, {"unit_id": 1, "rows": [ROW]}), _response(200, PREDS), _response(200, RUL),
    )
    assert c.health() == HEALTH
    assert c.model_info()["model_id"] == "FD001_lightgbm_none_cv"
    assert c.engines() == [{"unit_id": 1, "n_cycles": 31, "last_cycle": 31}]
    assert c.history(1)["rows"] == [ROW]
    preds = c.predictions(1)
    assert [p["predicted_rul"] for p in preds["points"]] == [120.5, 118.0]
    assert preds["benchmark_terminal_rul"] == 112
    assert c.predict_rul([ROW, {**ROW, "cycle": 2}])["warnings"] == RUL["warnings"]

    calls = [(a.args[0], a.args[1]) for a in session.request.call_args_list]
    assert calls == [("GET", f"{BASE}/health"), ("GET", f"{BASE}/model/info"), ("GET", f"{BASE}/engines"),
                     ("GET", f"{BASE}/engines/1/history"), ("GET", f"{BASE}/engines/1/predictions"),
                     ("POST", f"{BASE}/predict/rul")]
    assert all(a.kwargs["timeout"] == 2.5 for a in session.request.call_args_list)
    assert session.request.call_args_list[-1].kwargs["json"] == {"history": [ROW, {**ROW, "cycle": 2}]}


@pytest.mark.parametrize("exc", [requests.ConnectionError("refused"), requests.Timeout("slow")])
def test_client_unreachable_raises_clear_error(exc):
    c, _ = _client(side_effect=exc)
    with pytest.raises(ApiUnavailableError) as info:
        c.health()
    msg = str(info.value)
    assert BASE in msg and "uvicorn aegisml.serving.api:app" in msg


@pytest.mark.parametrize("status, payload, text, expect", [
    (404, {"detail": "unknown unit_id 999"}, None, "unknown unit_id 999"),
    (422, {"detail": [{"msg": "duplicate cycles: [1]"}]}, None, "duplicate cycles"),
    (500, None, "Internal Server Error", "Internal Server Error"),
])
def test_client_non_200_raises_with_status_and_detail(status, payload, text, expect):
    c, _ = _client(_response(status, payload, text))
    with pytest.raises(ApiResponseError) as info:
        c.predictions(999)
    assert info.value.status_code == status
    assert f"HTTP {status}" in str(info.value) and expect in str(info.value)


def test_client_rejects_unexpected_body():
    c, _ = _client(_response(200, {"status": "ok"}), _response(200, {"not": "a list"}))
    with pytest.raises(ApiResponseError, match="missing keys"):
        c.health()
    with pytest.raises(ApiResponseError, match="expected a JSON list"):
        c.engines()


def test_client_empty_history_is_not_sent():
    c, session = _client()
    with pytest.raises(ValueError):
        c.predict_rul([])
    session.request.assert_not_called()


def test_base_url_from_env(monkeypatch):
    monkeypatch.delenv("AEGISML_API_URL", raising=False)
    assert base_url_from_env() == DEFAULT_BASE_URL == "http://localhost:8000"
    monkeypatch.setenv("AEGISML_API_URL", "http://example:9000/")
    assert base_url_from_env() == "http://example:9000"
    assert AegisClient().base_url == "http://example:9000"


# ---------- CSV upload ----------

def test_parse_engine_csv_sorts_and_validates(tmp_path):
    header = "unit_id," + ",".join(ROW)
    lines = [header] + [f"7,{c}," + ",".join(str(v) for k, v in ROW.items() if k != "cycle") for c in (3, 1, 2)]
    p = tmp_path / "e.csv"
    p.write_text("\n".join(lines))
    rows = parse_engine_csv(p)
    assert [r["cycle"] for r in rows] == [1, 2, 3] and "unit_id" not in rows[0]
    assert set(rows[0]) == set(ROW)

    p.write_text("\n".join([header, lines[1], lines[1]]))
    with pytest.raises(UploadError, match="duplicate"):
        parse_engine_csv(p)
    p.write_text("cycle,sensor_2\n1,5.0\n")
    with pytest.raises(UploadError, match="Missing columns"):
        parse_engine_csv(p)
