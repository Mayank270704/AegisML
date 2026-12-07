"""Smoke tests that execute dashboard/app.py with Streamlit's AppTest (no server, no network).

A broken import, a Streamlit API that no longer exists, or an exception anywhere on the page fails
these tests, so CI catches it.
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.client import AegisClient  # noqa: E402
from dashboard.theme import DISCLAIMER, START_COMMAND  # noqa: E402

APP = str(ROOT / "dashboard" / "app.py")
ROWS = [{"cycle": c, **{f"setting_{i}": 0.0 for i in range(1, 4)},
         **{f"sensor_{i}": 500.0 + c * 0.1 + i for i in range(1, 22)}} for c in range(1, 26)]
PREDICTIONS = {u: [{"cycle": r["cycle"], "predicted_rul": max(0.0, rul + 25 - r["cycle"])} for r in ROWS]
               for u, rul in ((1, 150.0), (2, 50.0), (3, 10.0))}
FAKE = {
    "health": {"status": "ok", "version": "0.1.0", "model_loaded": True},
    "model_info": {"model_id": "FD001_fake_cv", "model_name": "ridge", "cap": None,
                   "trained_at": "2026-01-01T00:00:00+00:00", "feature_version": "v1", "n_features": 42,
                   "sensors": ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8"],
                   "validation_metrics": {"trunc_rmse_mean": 1.5, "n_folds": 5}, "serving_note": "test bundle"},
    "engines": [{"unit_id": u, "n_cycles": len(ROWS), "last_cycle": len(ROWS)} for u in PREDICTIONS],
}


def run_app(timeout: float = 60) -> AppTest:
    return AppTest.from_file(APP, default_timeout=timeout).run()


def test_app_runs_when_api_is_down(monkeypatch):
    monkeypatch.setenv("AEGISML_API_URL", "http://127.0.0.1:9")  # nothing listens on the discard port
    at = run_app()
    assert not at.exception, [e.value for e in at.exception]
    assert START_COMMAND in [c.value for c in at.code]
    assert any(DISCLAIMER in m.value for m in at.markdown)
    assert [b.label for b in at.button] == ["Refresh"]


def test_app_renders_every_section_with_a_fake_api(monkeypatch):
    monkeypatch.setenv("AEGISML_API_URL", "http://fake-api.test")
    monkeypatch.setattr(AegisClient, "health", lambda self: FAKE["health"])
    monkeypatch.setattr(AegisClient, "model_info", lambda self: FAKE["model_info"])
    monkeypatch.setattr(AegisClient, "engines", lambda self: FAKE["engines"])
    monkeypatch.setattr(AegisClient, "history", lambda self, u: {"unit_id": u, "rows": ROWS})
    monkeypatch.setattr(AegisClient, "predictions", lambda self, u: {
        "unit_id": u, "points": PREDICTIONS[u], "benchmark_terminal_rul": 100, "disclaimer": DISCLAIMER})
    monkeypatch.setattr(AegisClient, "predict_rul", lambda self, rows: {
        "predicted_rul": 150.0, "model_id": "FD001_fake_cv", "cycles_used": len(rows),
        "last_cycle": rows[-1]["cycle"], "warnings": ["short history: 5 cycles < 20"], "disclaimer": DISCLAIMER})

    at = run_app()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any(DISCLAIMER in m.value for m in at.markdown)
    headings = [m.value for m in at.markdown if m.value.startswith("## ")]
    assert headings == ["## Estimated remaining cycles over time", "## Sensor readings", "## Fleet", "## Model"]
    assert at.multiselect[0].value == ["sensor_2", "sensor_3", "sensor_4", "sensor_7"]
    fleet = next(d.value for d in at.dataframe if "Review band" in d.value.columns)
    assert list(fleet["Engine"]) == [3, 2, 1]  # lowest estimated remaining cycles first
    assert list(fleet["Review band"]) == ["Urgent review", "Investigate", "Monitor"]


def test_hero_is_rendered_with_st_iframe():
    """The hero must go through st.iframe (st.components.v1.html is deprecated)."""
    source = Path(APP).read_text(encoding="utf-8")
    assert "st.iframe(engine_hero_html(" in source
    assert "components.v1" not in source
