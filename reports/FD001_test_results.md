# FD001 test-set results

Generated 2026-12-07T09:27:56+00:00 by `scripts/final_test_eval.py`. Test-set run number 1 in `reports/test_runs.json`.
Test rows: last observed cycle of each of 100 test engines, scored against the provided terminal RUL. Predictions clipped at >= 0. NASA score: lower is better.
Roles were fixed before this run in `configs/FD001_model_roles.json` (see `docs/decisions.md`).
Values rounded for display; full precision in the CSV files.

## Metrics per model

| candidate | role | artifact | n | MAE | RMSE | R2 | NASA sum | NASA mean |
|---|---|---|---|---|---|---|---|---|
| ridge_none | headline (pre-registered rule) | artifacts/FD001_ridge_none_cv | 100 | 22.91 | 27.54 | 0.561 | 3689.6 | 36.90 |
| lightgbm_none | serving (post-hoc) | artifacts/FD001_lightgbm_none_cv | 100 | 17.53 | 24.88 | 0.642 | 8707.6 | 87.08 |
| random_forest_none |  | artifacts/FD001_random_forest_none_cv | 100 | 18.06 | 25.73 | 0.617 | 15075.9 | 150.76 |

## By true-RUL band

Mean signed error = mean(pred - true); positive means late (over-estimated RUL).

| candidate | 0-50 RMSE (n=33) | 0-50 mean signed err | 51-125 RMSE (n=56) | 51-125 mean signed err | >125 RMSE (n=11) | >125 mean signed err |
|---|---|---|---|---|---|---|
| ridge_none | 21.96 | 11.63 | 31.74 | 19.33 | 17.86 | 1.18 |
| lightgbm_none | 10.68 | 3.41 | 30.38 | 14.99 | 24.18 | -0.09 |
| random_forest_none | 12.91 | 5.55 | 31.64 | 16.04 | 20.48 | -5.73 |

## 10 worst test engines by absolute error: lightgbm_none (serving model)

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

## Figures

![ridge_none](figures/FD001_test_scatter_ridge_none.png)
![lightgbm_none](figures/FD001_test_scatter_lightgbm_none.png)
![random_forest_none](figures/FD001_test_scatter_random_forest_none.png)
