# AegisML dashboard

Minimal Streamlit front end for the AegisML inference API. It talks to the API over HTTP only
and never loads the model itself. Research prototype on simulated NASA C-MAPSS data; not for
maintenance decisions.

## Run

Start the API first, then the dashboard (two terminals, from the repo root):

```
pip install -r requirements-api.txt -r requirements-dashboard.txt
uvicorn aegisml.serving.api:app --app-dir src --port 8000
streamlit run dashboard/app.py
```

The API base URL is read from `AEGISML_API_URL` (default `http://localhost:8000`):

```powershell
$env:AEGISML_API_URL = "http://localhost:8000"; streamlit run dashboard/app.py
```

API responses are cached for 60 s; use **Refresh data** in the sidebar to reload.

## What is shown

- Sidebar: API status (`/health`), model id, training time and validation metrics exactly as
  returned by `/model/info`, and an engine selector (`/engines`).
- Latest estimated remaining cycles for the selected engine (its stored history sent to
  `POST /predict/rul`), its review band, any warnings returned by the API, and the disclaimer.
- Estimated remaining cycles over the engine's cycles (`/engines/{id}/predictions`). The
  "benchmark label" marker is the label published with the benchmark for the last recorded cycle,
  shown for comparison only.
- Sensor readings over cycles (`/engines/{id}/history`), default: the first 4 model sensors.
- Fleet table: latest estimate and review band per engine, lowest estimate first.
- Optional CSV upload (one engine, `unit_id`, `cycle`, `setting_1..3`, `sensor_1..21`) sent to
  `POST /predict/rul`.

## Review bands

Thresholds live in `dashboard/config.yaml` (`dashboard/bands.py` applies them):

| estimated remaining cycles | band |
|---|---|
| <= 30 | urgent review |
| > 30 and <= 75 | investigate |
| > 75 | monitor |

What they mean: a way to sort engines for a human to look at, based on the model's point estimate.

What they do not mean: they are a **prototype policy, not validated maintenance thresholds**. They
were not derived from cost, safety or reliability analysis, the estimate behind them has
substantial error (see `reports/FD001_test_results.md`), and an engine in "monitor" is not shown
to be safe. Do not use them to schedule or defer maintenance.
