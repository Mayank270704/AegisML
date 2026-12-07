# AegisML

AegisML is a research prototype for estimating the remaining useful life (RUL) of turbofan engines
on the NASA C-MAPSS FD001 simulation benchmark. It covers the full path from raw files to a served
model: schema-checked loading and a data audit, leakage-safe per-engine features, engine-grouped
cross-validation with a selection rule fixed before results were seen, a one-time test-set
evaluation, a versioned model bundle, a FastAPI inference service and a Streamlit dashboard that
talks to it over HTTP.

**Scope.** C-MAPSS is a simulated benchmark. Nothing in this repository has been validated on real
engines or used in real maintenance. It is for research and education only and must not be used for
maintenance or safety decisions.

## Architecture

```mermaid
flowchart LR
    raw["Raw NASA files<br/>data/raw (not committed)"] --> audit["Audit and schema checks<br/>scripts/audit_data.py"]
    audit --> feats["Leakage-safe features<br/>scripts/build_features.py"]
    feats --> cv["Engine-grouped CV and<br/>pre-registered selection<br/>scripts/cv_select.py"]
    cv --> bundle["Model bundle<br/>artifacts/FD001_lightgbm_none_cv"]
    cv -.-> test["One-time test evaluation<br/>scripts/final_test_eval.py"]
    bundle --> api["FastAPI service<br/>src/aegisml/serving"]
    api -->|HTTP| dash["Streamlit dashboard<br/>dashboard/"]
```

## Results

Test set: the 100 FD001 test engines, scored at their last observed cycle against the benchmark
terminal RUL, evaluated **once** (run log: [reports/test_runs.json](reports/test_runs.json)).
`ridge_none` is the headline result, the pick of the pre-registered rule. `lightgbm_none` is the
serving model, a post-hoc choice made from the cross-validation band table before the test set was
used. Copied from [reports/FD001_test_results.md](reports/FD001_test_results.md):

| candidate | role | artifact | n | MAE | RMSE | R2 | NASA sum | NASA mean |
|---|---|---|---|---|---|---|---|---|
| ridge_none | headline (pre-registered rule) | artifacts/FD001_ridge_none_cv | 100 | 22.91 | 27.54 | 0.561 | 3689.6 | 36.90 |
| lightgbm_none | serving (post-hoc) | artifacts/FD001_lightgbm_none_cv | 100 | 17.53 | 24.88 | 0.642 | 8707.6 | 87.08 |
| random_forest_none |  | artifacts/FD001_random_forest_none_cv | 100 | 18.06 | 25.73 | 0.617 | 15075.9 | 150.76 |

Only the serving bundle is committed; the other two are rebuilt with `scripts/cv_select.py` and
`scripts/refit_candidate.py`.

- Cross-validation results and band tables: [reports/FD001_cv_results.md](reports/FD001_cv_results.md)
- Full test report (bands, worst engines, scatter plots): [reports/FD001_test_results.md](reports/FD001_test_results.md)
- Why the headline and serving models differ: [docs/decisions.md](docs/decisions.md)
- Model card: [docs/model_card.md](docs/model_card.md)

## Quickstart (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-api.txt -r requirements-dashboard.txt
```

The serving bundle `artifacts/FD001_lightgbm_none_cv/` is committed, so the API starts without
re-training. The demo-engine endpoints need the raw files: download C-MAPSS and put
`train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/raw/` (see
[data/README.md](data/README.md)).

Serve:

```powershell
uvicorn aegisml.serving.api:app --app-dir src --port 8000      # terminal 1
streamlit run dashboard/app.py                                 # terminal 2, http://localhost:8501
```

Reproduce the pipeline (needs `data/raw`):

```powershell
python scripts/audit_data.py --subset FD001
python scripts/build_features.py --subset FD001
python scripts/train_eval.py --subset FD001       # single 80/20 split comparison (step 3)
python scripts/cv_select.py --subset FD001        # 5-fold CV + selection rule (last run: 1427 s)
python scripts/refit_candidate.py --subset FD001 --candidate lightgbm_none
python scripts/export_input_ranges.py             # input ranges for API warnings
```

`scripts/final_test_eval.py` evaluates bundles on the test set; it refuses to run without
`--confirm` and logs every run in `reports/test_runs.json`. The reported test results come from its
single run; re-running it is visible in that log.

## Quickstart (Docker)

```powershell
docker compose up --build
```

API on http://localhost:8000 (`/health`, `/docs`), dashboard on http://localhost:8501, both bound to
127.0.0.1. The images do not contain the NASA files: `./data/raw` is mounted read-only into the API
container. Without it, the API still serves `/health`, `/model/info` and `/predict/rul`, and
`/engines` is empty.

## Project layout

```
src/aegisml/            library: data loading/audit, labels, splits, features, models, metrics,
                        selection rule, bundles, test-set evaluation, serving/ (inference + FastAPI)
scripts/                pipeline entry points (audit, features, train/CV, refit, test eval, ranges)
dashboard/              Streamlit app, HTTP client, review bands (config.yaml)
tests/                  pytest suite (synthetic data only)
reports/                CV and test reports, figures, test-run log
docs/                   decisions log, model card, API contract
configs/                model roles (headline / serving)
artifacts/              model bundles; only FD001_lightgbm_none_cv is committed
data/                   raw and processed data (not committed)
Dockerfile.api, Dockerfile.dashboard, docker-compose.yml, .github/workflows/ci.yml
```

## Testing

```powershell
ruff check .
python -m pytest
```

All tests use small synthetic trajectories and temporary bundles, so they run without `data/raw`.
Tests that need the real files must be marked `@pytest.mark.data`; they are skipped automatically
when `data/raw/train_FD001.txt` is missing. CI (GitHub Actions) runs ruff and pytest on Python 3.11
and 3.13 and builds both Docker images without pushing.

## Limitations

- One subset only (FD001: one operating condition, one fault mode); simulated data.
- Point estimates only, no uncertainty intervals; errors of tens of cycles occur on test engines.
- Small evaluation sets (20 validation engines per fold, 100 test engines); cross-validation did not
  separate the top candidates.
- The NASA score is dominated by a few badly late predictions; read it with RMSE and the band tables.
- The serving model is a documented post-hoc choice, not the output of the pre-registered rule.
- Dashboard review bands are a prototype policy, not validated maintenance thresholds.

See [docs/model_card.md](docs/model_card.md) for failure modes by RUL band and the worst test engines.

## Roadmap

- FD002-FD004 (multiple operating conditions and fault modes), with condition-aware normalisation.
- Anomaly detection on sensor trajectories.
- SHAP explanations for individual estimates.
- Uncertainty intervals (e.g. quantile models or conformal prediction).
- Sequence models (1D-CNN / LSTM) compared under the same engine-grouped protocol.

## Data source and citation

Data: NASA C-MAPSS turbofan engine degradation simulation data set, from the NASA data portal
(https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). The raw files are not
redistributed here; check the source page for terms of use.

If you use the data, cite: A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation
Modeling for Aircraft Engine Run-to-Failure Simulation", International Conference on Prognostics
and Health Management (PHM 2008).
