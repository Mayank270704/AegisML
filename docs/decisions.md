# Decisions

## 2026-12-07 09:26 UTC (14:56 IST) - FD001 model choice before test evaluation

Both decisions below were made before any test-set evaluation. At the time of writing,
`reports/test_runs.json` does not exist and `scripts/final_test_eval.py` has not been run
on any bundle. Machine-readable copy: `configs/FD001_model_roles.json`.

### 1. Headline model: ridge_none (pre-registered rule, unchanged)

Source: `scripts/cv_select.py`, 5-fold engine-grouped CV over the 100 FD001 training engines,
sensor selection re-fitted per fold, truncated cut rows (5 per validation engine x cut seeds
0, 1, 2), scored against true uncapped RUL. Report: `reports/FD001_cv_results.md`.

Rule (`src/aegisml/selection.py`, fixed before results were seen):

```
1. best = the candidate with the lowest mean truncated RMSE across folds.
2. contenders = candidates whose mean truncated RMSE <= best mean + 1 standard error of best,
   where SE = (sample std of best's per-fold truncated RMSE, ddof=1) / sqrt(number of folds).
3. Among contenders, pick the lowest mean truncated NASA score (mean per-row score; penalises
   late predictions). Contenders within 1% of that lowest NASA score are tied; among
   tied ones pick the smallest mean pickled model size, then the shortest mean training time.
All scores are against the true, uncapped RUL on truncated cut rows of validation engines.
```

Outcome: best by mean truncated RMSE = ridge_none (35.52, std 6.34, 1 SE = 2.836, threshold
38.357). Six contenders: ridge_none, random_forest_none, lightgbm_none, lightgbm_125,
random_forest_125, ridge_125. Lowest mean truncated NASA among them: ridge_none (465.35).
Selected: ridge_none. Bundle: `artifacts/FD001_ridge_none_cv`. The rule is not changed.

### 2. Serving model (API, dashboard): lightgbm_none - post-hoc

This choice was made after seeing the CV results and is not the output of the pre-registered
rule. It is based only on the CV band table in `reports/FD001_cv_results.md` (truncated rows
pooled over folds), not on test data.

Reason: CV did not separate the six contenders (all within 1 SE of the best), and among the
three uncapped contenders ridge_none has the largest error and late bias at true RUL 0-50, the
region that matters for maintenance decisions.

| candidate | 0-50 RMSE (n=423) | 0-50 mean signed err | 51-125 RMSE (n=622) | 51-125 mean signed err | >125 RMSE (n=455) | >125 mean signed err |
|---|---|---|---|---|---|---|
| ridge_none | 25.22 | 13.40 | 37.15 | 26.14 | 42.28 | -18.30 |
| random_forest_none | 14.41 | 6.65 | 34.79 | 17.68 | 49.78 | -14.70 |
| lightgbm_none | 11.99 | 4.95 | 35.40 | 17.47 | 50.13 | -13.89 |

Known costs of this choice, from the same CV report: lightgbm_none has a higher mean
truncated RMSE (35.96 vs 35.52), a higher mean truncated NASA score (2483.00 vs 465.35) and a
higher >125 band RMSE (50.13 vs 42.28) than ridge_none. random_forest_none is close to
lightgbm_none in the 0-50 band (14.41 / +6.65) but is about 28x larger (48.47 vs 1.71 MB mean
pickled size) and slower to train (102.25 vs 20.88 s mean fit time).

Bundle: `artifacts/FD001_lightgbm_none_cv`, refitted on all 100 training engines with
`scripts/refit_candidate.py` (same code path as cv_select.py's refit).

### 3. Test-set protocol

- The test set is evaluated once, in a single `scripts/final_test_eval.py` run, for the three
  uncapped contenders: ridge_none, lightgbm_none, random_forest_none
  (`artifacts/FD001_random_forest_none_cv` also refitted with `scripts/refit_candidate.py`).
- All three results are reported. ridge_none is the headline result; lightgbm_none is the
  serving model.
- Nothing is selected, retuned or refitted based on test results.
- Capped candidates (cap 125) are not evaluated on the test set.

## 2026-12-07 09:27:56 UTC - FD001 test evaluation record (written after the run)

- `scripts/final_test_eval.py` was run once, for ridge_none, lightgbm_none and
  random_forest_none, and completed without error. It is run 1 in `reports/test_runs.json`.
  No re-run.
- Results: `reports/FD001_test_results.md` (and `.csv`, `FD001_test_bands.csv`,
  `FD001_test_predictions.csv`). The decisions above were not changed.
- Before the test run, the lightgbm_none and random_forest_none refits were done twice: the
  first pass stored CV-summary floats that differed from `reports/FD001_cv_results.csv` in the
  last digit (CSV parsing precision). `refit_candidate.py` now reads with
  `float_precision="round_trip"`, and both bundles were refitted with `--overwrite`. Model
  fitting does not depend on those values; this changed metadata only.
