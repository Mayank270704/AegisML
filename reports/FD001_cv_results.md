# FD001 cross-validated model selection

Generated 2026-12-07T09:14:49+00:00 by `scripts/cv_select.py`. Runtime 1427 s.
100 training engines, 5 engine-grouped folds (shuffle seed 42), model seed 42. Truncated view: 5 cut rows per validation engine for each cut seed [0, 1, 2]. Sensors re-selected on each fold's training engines.
The test set was not used.

## Selection rule (fixed before results)

```
1. best = the candidate with the lowest mean truncated RMSE across folds.
2. contenders = candidates whose mean truncated RMSE <= best mean + 1 standard error of best,
   where SE = (sample std of best's per-fold truncated RMSE, ddof=1) / sqrt(number of folds).
3. Among contenders, pick the lowest mean truncated NASA score (mean per-row score; penalises
   late predictions). Contenders within 1% of that lowest NASA score are tied; among
   tied ones pick the smallest mean pickled model size, then the shortest mean training time.
All scores are against the true, uncapped RUL on truncated cut rows of validation engines.
```

## Cross-validation results (mean and sample std over folds)

All scores are against the true, uncapped RUL; predictions clipped at >= 0. `cap` is the training-target cap only. trunc NASA = mean per-row NASA score (lower is better). Sorted by mean truncated RMSE. Values rounded for display; full precision in `FD001_cv_results.csv` and `FD001_cv_folds.csv`.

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

## Truncated rows by true-RUL band (pooled over folds)

Mean signed error = mean(pred - true); positive means late (over-estimated RUL).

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

## Selected

- Best by mean truncated RMSE: **ridge_none**; 1 SE = 2.836, so the contender threshold is 38.357.
- Contenders: ridge_none, random_forest_none, lightgbm_none, lightgbm_125, random_forest_125, ridge_125.
- Lowest mean truncated NASA among contenders (with ties within 1%): ridge_none.
- **Selected: ridge_none** -> `artifacts/FD001_ridge_none_cv` (refitted on all 100 engines).

![signed error by band](figures/FD001_cv_band_error.png)
