# AegisML inference API

FastAPI service for remaining-useful-life (RUL) estimates from one engine's cycle history.
Research prototype on simulated C-MAPSS data. Not for maintenance decisions.

Code: `src/aegisml/serving/api.py` (HTTP layer), `src/aegisml/serving/inference.py` (validation,
features, prediction). Tests: `tests/test_api.py`.

## Run

```
pip install -r requirements-api.txt
python scripts/export_input_ranges.py          # once per bundle: writes input_ranges.json
uvicorn aegisml.serving.api:app --app-dir src --port 8000
```

Configuration (environment variables, read once at startup):

| variable | default | meaning |
|---|---|---|
| `AEGISML_ARTIFACT` | `artifacts/FD001_lightgbm_none_cv` | model bundle folder (`model.joblib`, `metadata.json`, optional `input_ranges.json`) |
| `AEGISML_DATA_DIR` | `data/raw` | folder with `test_FD001.txt` (demo engines) and `RUL_FD001.txt` (demo benchmark labels) |

The bundle and the demo data are loaded once at startup. Each request's method, path, status and
latency is logged by the `aegisml.serving` logger. Interactive schema: `http://localhost:8000/docs`.

## Contract

| method | path | response |
|---|---|---|
| GET | `/health` | `{"status": "ok", "version": "<package version>", "model_loaded": true}` |
| GET | `/model/info` | `{"model_id", "model_name", "cap", "trained_at", "feature_version", "n_features", "sensors", "validation_metrics", "serving_note"}` |
| POST | `/predict/rul` | `{"predicted_rul": float, "model_id": str, "cycles_used": int, "last_cycle": int, "warnings": [str], "disclaimer": str}` |
| GET | `/engines` | `[{"unit_id": int, "n_cycles": int, "last_cycle": int}]` (demo engines = FD001 test trajectories) |
| GET | `/engines/{unit_id}/history` | `{"unit_id", "rows": [{"cycle", "setting_1".."setting_3", "sensor_1".."sensor_21"}]}` |
| GET | `/engines/{unit_id}/predictions` | `{"unit_id", "points": [{"cycle": int, "predicted_rul": float}], "benchmark_terminal_rul": int \| null, "disclaimer": str}` |

Every response that contains a prediction carries
`"disclaimer": "Research prototype on simulated C-MAPSS data. Not for maintenance decisions."`

### POST /predict/rul

Body: `{"history": [row, ...]}` with 1 to 1000 rows of one engine, in any order. Each row has
exactly these fields: `cycle` (integer >= 1), `setting_1`..`setting_3` and `sensor_1`..`sensor_21`
(finite numbers). Extra fields, missing fields, NaN/Infinity, non-numeric values, duplicate
cycles and an empty or missing history are rejected with **422**.

The service sorts rows by cycle, builds features with the bundle's own `FeatureConfig` (same
`build_features` as training), checks that the feature columns equal the bundle's feature list
exactly, predicts on the last row and clips the estimate at >= 0.

Warnings (strings in `warnings`; the request still succeeds):

- `short history: N cycles < 20 (rolling features partly undefined)`: fewer than 20 rows (the
  longest rolling window of the bundle's feature config).
- `early in engine life: N cycles observed; on the FD001 test set the largest over-estimates came
  from engines observed for under 80 cycles (see reports/FD001_test_results.md)`: last cycle < 80.
- `out of training range: <column>`: a value outside the [min, max] seen on the 100 FD001 training
  engines (from `input_ranges.json`; checked for `cycle`, settings and sensors). Disabled, with a
  startup log warning, if the bundle has no `input_ranges.json`.
- `non-consecutive cycles: K gap(s) in the cycle sequence; ...`: cycle numbers skip values; lag and
  rolling features treat the given rows as consecutive.

### GET /engines/{unit_id}/predictions

One point per cycle of the demo engine; the point at cycle t uses only rows with cycle <= t
(features are causal, so this equals `/predict/rul` on that prefix). `benchmark_terminal_rul` is
the `RUL_FD001.txt` label for the engine's last observed cycle, shown for demo comparison only;
`null` if the label file is absent. Unknown `unit_id` returns **404**.

### Errors

- 404: `{"detail": "unknown unit_id <id>"}`
- 422: `{"detail": [{"type", "loc", "msg", ...}]}` (FastAPI validation format; a rejected NaN or
  Infinity input is echoed as the string `"nan"` / `"inf"`, since JSON cannot encode it).

## Examples

PowerShell (`Invoke-RestMethod`):

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/model/info
Invoke-RestMethod http://localhost:8000/engines
Invoke-RestMethod http://localhost:8000/engines/1/history
Invoke-RestMethod http://localhost:8000/engines/1/predictions

# Predict from a demo engine's stored history
$rows = (Invoke-RestMethod http://localhost:8000/engines/1/history).rows
$body = @{ history = $rows } | ConvertTo-Json -Depth 4
Invoke-RestMethod http://localhost:8000/predict/rul -Method Post -ContentType "application/json" -Body $body
```

curl (`curl.exe` on Windows):

```
curl http://localhost:8000/health
curl http://localhost:8000/engines/1/predictions
curl -X POST http://localhost:8000/predict/rul -H "Content-Type: application/json" -d @history.json
```

where `history.json` holds `{"history": [{"cycle": 1, "setting_1": ..., "sensor_21": ...}, ...]}`.
