# FD001 validation results

Generated 2026-12-07T08:43:48+00:00 by `scripts/train_eval.py` (seed 42).
Train: 80 engines / 16779 rows. Validation: 20 engines / 3852 rows (truncated view: 100 rows, 5 seeded random cuts per engine).

All scores use the true, uncapped RUL; predictions are clipped at >= 0. `cap` is the
training-target cap only. Sorted by truncated RMSE (the model-selection metric).
Values are rounded for display; full precision is in the CSV. NASA score: lower is better.

| model | cap | trunc_rmse | trunc_mae | trunc_r2 | trunc_nasa_sum | trunc_nasa_mean | all_rmse | all_mae | all_r2 | all_nasa_mean | train_time_s | predict_time_s | model_size_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm | none | 29.51 | 22.60 | 0.694 | 11310.6 | 113.11 | 27.71 | 20.11 | 0.784 | 135.19 | 41.47 | 0.516 | 1.71 |
| random_forest | none | 29.60 | 21.92 | 0.692 | 11104.7 | 111.05 | 27.41 | 19.72 | 0.788 | 110.77 | 112.30 | 0.721 | 49.25 |
| ridge | 125 | 30.16 | 22.95 | 0.680 | 5222.9 | 52.23 | 34.42 | 25.74 | 0.666 | 177.07 | 3.89 | 0.088 | 0.01 |
| lightgbm | 125 | 30.26 | 22.16 | 0.678 | 11594.4 | 115.94 | 33.40 | 23.39 | 0.686 | 233.73 | 14.02 | 0.158 | 1.73 |
| random_forest | 125 | 30.46 | 22.37 | 0.674 | 12183.0 | 121.83 | 33.66 | 23.62 | 0.681 | 252.34 | 142.15 | 0.111 | 34.96 |
| ridge | none | 34.65 | 27.92 | 0.578 | 12574.5 | 125.74 | 32.40 | 25.77 | 0.704 | 114.52 | 0.56 | 0.021 | 0.01 |
| mean | 125 | 53.61 | 44.26 | -0.011 | 223140.6 | 2231.41 | 60.53 | 50.84 | -0.032 | 4635.72 | 0.03 | 0.002 | 0.00 |
| mean | none | 55.95 | 47.04 | -0.101 | 243320.6 | 2433.21 | 60.76 | 51.53 | -0.040 | 4031.83 | 0.05 | 0.000 | 0.00 |

Selected: **lightgbm**, cap **none** (lowest truncated RMSE). Saved to `artifacts/FD001_lightgbm_none`.

![pred vs true](figures/FD001_val_scatter.png)
![residuals](figures/FD001_val_residuals.png)
