# Model card: AegisML FD001 serving model (lightgbm_none)

Research prototype on simulated NASA C-MAPSS data. Not for maintenance decisions.

All metric tables below are copied verbatim from the report files named above each table.
Decision history: [docs/decisions.md](decisions.md). API: [docs/api.md](api.md).

## Model details

| field | value |
|---|---|
| Bundle | `artifacts/FD001_lightgbm_none_cv/` (`model.joblib`, `metadata.json`, `input_ranges.json`) |
| Candidate | `lightgbm_none`: LightGBM regressor, training target = uncapped RUL |
| Estimator settings | `LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=2, random_state=42)`; no hyperparameter search |
| Trained on | all 100 FD001 training engines, 20631 rows (refit after cross-validation) |
| Trained at | 2026-12-07T09:25:14+00:00 |
| Library versions | python 3.13.7, scikit-learn 1.9.0, lightgbm 4.7.0, numpy 2.5.3, pandas 3.0.5, joblib 1.5.3 |
| Output | estimated remaining useful life (cycles) at the last observed cycle, clipped at >= 0; point estimate only |
| Role | **serving model** for the API and dashboard, chosen post-hoc (see below). The **headline result** is `ridge_none`, the pick of the pre-registered selection rule |

## Intended use

- Research and education on remaining-useful-life estimation with a public simulated benchmark.
- A decision-support **demo**: showing how an estimate, its warnings and its known error profile
  can be presented to a person, through `docs/api.md` and the Streamlit dashboard.

## Not intended use

- Real maintenance planning, scheduling or deferral, for any engine or machine.
- Any safety-critical or airworthiness decision.
- Use on data other than C-MAPSS FD001-like trajectories (other operating conditions, fault modes,
  sensors or real fleet data) without new data, re-training and re-validation.

## Data

- NASA C-MAPSS turbofan engine degradation simulation, subset **FD001**: simulated run-to-failure
  trajectories, one operating condition and one fault mode. Simulated data, not real engines.
- Training set: 100 engines, each run to failure; RUL label = last cycle - current cycle.
- Test set: 100 engines truncated before failure, with the benchmark terminal RUL for the last
  observed cycle (`RUL_FD001.txt`). Used once, for final reporting only.
- Raw files are not in the repository; see [data/README.md](../data/README.md).

## Features

Built by `src/aegisml/features.py` (`FeatureConfig` version `v1`), per engine and causal: the
feature at cycle t uses only cycles <= t of the same engine.

- Sensors: near-constant sensors are dropped, chosen on the training engines only. 14 sensors are
  kept: sensor_2, sensor_3, sensor_4, sensor_7, sensor_8, sensor_9, sensor_11, sensor_12,
  sensor_13, sensor_14, sensor_15, sensor_17, sensor_20, sensor_21.
- Per sensor: raw value, lags 1, 2, 3, first difference, and trailing mean, standard deviation and
  slope over windows 5, 10 and 20 cycles; plus `age_cycle`. 197 features in total.
- Missing values at the start of an engine's history (lags, slopes) are left as NaN; LightGBM
  handles them natively. No scaling.

## Training and selection procedure

1. Labels: uncapped RUL; a cap of 125 was evaluated as an alternative training target.
2. Candidates: mean baseline, ridge, random forest, LightGBM, each with cap none and cap 125.
3. Engine-grouped 5-fold cross-validation over the 100 training engines (`scripts/cv_select.py`),
   with sensor selection re-fitted on each fold's training engines.
4. Pre-registered selection rule (in `src/aegisml/selection.py`, quoted in
   [docs/decisions.md](decisions.md)) picked `ridge_none`, the **headline** model.
5. `lightgbm_none` was chosen post-hoc as the **serving** model, based only on the CV band table
   (lower error and lower late bias at true RUL 0-50, the region closest to failure). This choice
   was made and recorded before any test-set evaluation; see [docs/decisions.md](decisions.md).
6. The selected candidates were refitted on all 100 training engines (`scripts/refit_candidate.py`
   for `lightgbm_none`).

## Evaluation protocol

- Unit of independence: the engine. No row-level splits; nothing is fitted on validation or test rows.
- Cross-validation scores use **truncated cut rows**: 5 random cut cycles per validation engine,
  repeated for cut seeds 0, 1 and 2, to mimic how test engines are cut off before failure. All-rows
  scores are also reported. Scores are against the true, uncapped RUL; predictions are clipped at >= 0.
- Test set: evaluated **once**, for the three uncapped contenders (`ridge_none`, `lightgbm_none`,
  `random_forest_none`), after the roles were fixed in `configs/FD001_model_roles.json`. Every test
  run is logged in [reports/test_runs.json](../reports/test_runs.json) (one entry).
- Metrics: MAE, RMSE, R2 and the asymmetric NASA score (late predictions penalised more; lower is
  better), plus RMSE and mean signed error (pred - true; > 0 = late) per true-RUL band.

## Metrics

### Cross-validation (5 folds, training engines)

From [reports/FD001_cv_results.md](../reports/FD001_cv_results.md), section "Cross-validation results":

| candidate | trunc RMSE mean | trunc RMSE std | trunc MAE mean | trunc MAE std | trunc NASA mean | trunc NASA std | all RMSE mean | all RMSE std | fit s (mean) | size MB (mean) | contender |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ridge_none | 35.52 | 6.34 | 27.94 | 4.65 | 465.35 | 699.31 | 38.51 | 11.09 | 1.34 | 0.01 | yes |
| random_forest_none | 35.78 | 6.29 | 25.27 | 3.34 | 1454.67 | 2404.76 | 38.73 | 11.86 | 102.25 | 48.47 | yes |
| lightgbm_none | 35.96 | 6.05 | 25.16 | 3.35 | 2483.00 | 2599.37 | 39.34 | 11.41 | 20.88 | 1.71 | yes |
| lightgbm_125 | 36.83 | 9.22 | 24.45 | 5.57 | 8140.86 | 16083.41 | 46.18 | 13.67 | 19.76 | 1.73 | yes |
| random_forest_125 | 37.47 | 9.51 | 25.37 | 6.01 | 8409.14 | 16670.83 | 46.60 | 13.84 | 134.93 | 34.76 | yes |
| ridge_125 | 37.49 | 8.70 | 26.70 | 5.21 | 6501.81 | 11888.70 | 46.65 | 13.11 | 1.40 | 0.01 | yes |
| mean_125 | 60.61 | 6.84 | 49.62 | 4.59 | 25238.24 | 32736.63 | 70.77 | 10.94 | 0.00 | 0.00 |  |
| mean_none | 61.76 | 4.22 | 51.54 | 3.22 | 13597.68 | 18336.33 | 68.27 | 8.65 | 0.04 | 0.00 |  |

Truncated rows by true-RUL band, pooled over folds (same report):

| candidate | 0-50 RMSE (n=423) | 0-50 mean signed err | 51-125 RMSE (n=622) | 51-125 mean signed err | >125 RMSE (n=455) | >125 mean signed err |
|---|---|---|---|---|---|---|
| ridge_none | 25.22 | 13.40 | 37.15 | 26.14 | 42.28 | -18.30 |
| random_forest_none | 14.41 | 6.65 | 34.79 | 17.68 | 49.78 | -14.70 |
| lightgbm_none | 11.99 | 4.95 | 35.40 | 17.47 | 50.13 | -13.89 |
| lightgbm_125 | 11.02 | 4.51 | 19.76 | 4.31 | 63.64 | -52.30 |
| random_forest_125 | 13.75 | 6.41 | 20.15 | 4.33 | 64.32 | -53.04 |
| ridge_125 | 18.05 | 11.74 | 18.18 | 5.18 | 63.86 | -54.09 |
| mean_125 | 61.87 | 60.14 | 21.41 | -0.68 | 89.72 | -82.22 |
| mean_none | 82.49 | 81.18 | 29.57 | 20.40 | 71.42 | -61.51 |

### Test set (100 engines, evaluated once)

From [reports/FD001_test_results.md](../reports/FD001_test_results.md), section "Metrics per model":

| candidate | role | artifact | n | MAE | RMSE | R2 | NASA sum | NASA mean |
|---|---|---|---|---|---|---|---|---|
| ridge_none | headline (pre-registered rule) | artifacts/FD001_ridge_none_cv | 100 | 22.91 | 27.54 | 0.561 | 3689.6 | 36.90 |
| lightgbm_none | serving (post-hoc) | artifacts/FD001_lightgbm_none_cv | 100 | 17.53 | 24.88 | 0.642 | 8707.6 | 87.08 |
| random_forest_none |  | artifacts/FD001_random_forest_none_cv | 100 | 18.06 | 25.73 | 0.617 | 15075.9 | 150.76 |

By true-RUL band (same report):

| candidate | 0-50 RMSE (n=33) | 0-50 mean signed err | 51-125 RMSE (n=56) | 51-125 mean signed err | >125 RMSE (n=11) | >125 mean signed err |
|---|---|---|---|---|---|---|
| ridge_none | 21.96 | 11.63 | 31.74 | 19.33 | 17.86 | 1.18 |
| lightgbm_none | 10.68 | 3.41 | 30.38 | 14.99 | 24.18 | -0.09 |
| random_forest_none | 12.91 | 5.55 | 31.64 | 16.04 | 20.48 | -5.73 |

## Known failure modes

- **Late (over-estimated) predictions in the middle band.** In both cross-validation and the test
  set, the mean signed error of `lightgbm_none` is positive in the 0-50 and 51-125 bands, and the
  51-125 band has the largest RMSE on the test set (tables above). Over-estimates are the costly
  direction for maintenance.
- **Engines observed for few cycles.** Early in an engine's life the trajectory carries little
  degradation signal. Most of the ten worst test engines below were observed for fewer than 80
  cycles and were over-estimated. The API attaches an "early in engine life" warning below 80
  cycles and a "short history" warning below 20.
- **Inputs outside the training range.** Values outside the per-column min/max of the training
  engines (`input_ranges.json`) trigger an "out of training range" warning; the model has no
  guarantee there.

Ten worst test engines by absolute error, from
[reports/FD001_test_results.md](../reports/FD001_test_results.md):

| unit_id | last observed cycle | true RUL | predicted RUL | pred - true |
|---|---|---|---|---|
| 15 | 76 | 83 | 165.13 | 82.13 |
| 67 | 71 | 77 | 157.60 | 80.60 |
| 45 | 152 | 114 | 50.25 | -63.75 |
| 1 | 31 | 112 | 172.73 | 60.73 |
| 2 | 49 | 98 | 148.63 | 50.63 |
| 83 | 73 | 137 | 186.96 | 49.96 |
| 33 | 50 | 106 | 155.52 | 49.52 |
| 14 | 46 | 107 | 152.65 | 45.65 |
| 23 | 130 | 113 | 158.10 | 45.10 |
| 50 | 74 | 79 | 123.71 | 44.71 |

## Limitations

- **Single subset.** Only FD001 (one operating condition, one fault mode). Nothing here says how the
  model behaves on FD002-FD004 or on any real engine.
- **No uncertainty intervals.** The API returns a point estimate; errors of several tens of cycles
  occur on test engines (tables above).
- **Simulated data.** C-MAPSS is a simulation benchmark; results are not evidence about real aircraft
  engines or real maintenance outcomes.
- **Small evaluation sets.** 20 validation engines per fold and 100 test engines. Cross-validation
  did not separate the top candidates (see [docs/decisions.md](decisions.md)).
- **NASA score sensitivity.** The NASA score grows exponentially with error, so its sum and mean are
  dominated by a few badly late rows; its across-fold standard deviation exceeds its mean for every
  candidate in the CV table. Read it together with RMSE and the band tables.
- **Post-hoc serving choice.** The serving model was not the output of the pre-registered rule; the
  reason is recorded in [docs/decisions.md](decisions.md).
- **Review bands in the dashboard** (30 / 75 cycles) are a prototype policy, not validated
  maintenance thresholds.
