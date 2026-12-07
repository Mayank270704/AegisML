"""Cross-validation summary and the pre-registered model-selection rule.

The rule is fixed here, in code, before any CV results are seen, and is copied verbatim into
reports and model metadata. Do not tune it to the results.
"""
from __future__ import annotations

import math

import pandas as pd

TIE_TOL = 0.01  # relative NASA-score tolerance treated as a tie

SELECTION_RULE = f"""\
1. best = the candidate with the lowest mean truncated RMSE across folds.
2. contenders = candidates whose mean truncated RMSE <= best mean + 1 standard error of best,
   where SE = (sample std of best's per-fold truncated RMSE, ddof=1) / sqrt(number of folds).
3. Among contenders, pick the lowest mean truncated NASA score (mean per-row score; penalises
   late predictions). Contenders within {TIE_TOL:.0%} of that lowest NASA score are tied; among
   tied ones pick the smallest mean pickled model size, then the shortest mean training time.
All scores are against the true, uncapped RUL on truncated cut rows of validation engines."""

SUMMARY_METRICS = ("trunc_rmse", "trunc_mae", "trunc_nasa", "all_rmse", "train_time_s", "model_size_mb")


def summarize_folds(folds: pd.DataFrame, metrics=SUMMARY_METRICS) -> pd.DataFrame:
    """One row per candidate: <metric>_mean and <metric>_std (ddof=1) over folds, plus n_folds.

    `folds` has one row per (candidate, fold) with columns candidate, model, cap and the metrics.
    Sorted by mean truncated RMSE.
    """
    g = folds.groupby(["candidate", "model", "cap"], sort=False)
    agg = g[list(metrics)].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_folds"] = g.size()
    return agg.reset_index().sort_values("trunc_rmse_mean", kind="stable").reset_index(drop=True)


def select_candidate(summary: pd.DataFrame, tie_tol: float = TIE_TOL) -> dict:
    """Apply SELECTION_RULE to a summarize_folds() table. Returns the choice and the reasoning."""
    s = summary.sort_values("trunc_rmse_mean", kind="stable").reset_index(drop=True)
    best = s.iloc[0]
    se = float(best["trunc_rmse_std"]) / math.sqrt(int(best["n_folds"]))
    threshold = float(best["trunc_rmse_mean"]) + se
    contenders = s[s["trunc_rmse_mean"] <= threshold]
    min_nasa = float(contenders["trunc_nasa_mean"].min())
    tied = contenders[contenders["trunc_nasa_mean"] <= min_nasa * (1 + tie_tol)]
    chosen = tied.sort_values(["model_size_mb_mean", "train_time_s_mean"], kind="stable").iloc[0]
    return {
        "selected": chosen["candidate"],
        "model": chosen["model"],
        "cap": chosen["cap"],
        "best_by_rmse": best["candidate"],
        "best_rmse_se": se,
        "rmse_threshold": threshold,
        "contenders": contenders["candidate"].tolist(),
        "nasa_tied": tied["candidate"].tolist(),
        "rule": SELECTION_RULE,
    }
