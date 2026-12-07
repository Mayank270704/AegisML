"""Regression metrics for RUL, including the asymmetric NASA (PHM08) scoring function.

All functions take (y_true, y_pred) as array-likes of equal, non-zero length.
"""
from __future__ import annotations

import numpy as np

NASA_CLIP = 200.0  # |d| bound before exp(); see nasa_score


def _as_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Convert to 1-D float arrays and check they have the same, non-zero length."""
    t = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_pred, dtype=float).ravel()
    if t.shape != p.shape:
        raise ValueError(f"length mismatch: y_true {t.shape[0]}, y_pred {p.shape[0]}")
    if t.size == 0:
        raise ValueError("empty input")
    return t, p


def mae(y_true, y_pred) -> float:
    """Mean absolute error."""
    t, p = _as_arrays(y_true, y_pred)
    return float(np.mean(np.abs(p - t)))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error."""
    t, p = _as_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def r2(y_true, y_pred) -> float:
    """Coefficient of determination, 1 - SS_res / SS_tot. NaN if y_true is constant."""
    t, p = _as_arrays(y_true, y_pred)
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - float(np.sum((t - p) ** 2)) / ss_tot


def nasa_score(y_true, y_pred, reduce: str = "sum") -> float:
    """NASA / PHM08 asymmetric score; lower is better, 0 is perfect.

    d = y_pred - y_true. Per sample: s = exp(-d/13) - 1 if d < 0 (early prediction),
    s = exp(d/10) - 1 otherwise (late prediction, penalised more).
    d is clipped to [-200, 200] before exp() to avoid overflow; this caps the per-sample
    score at about exp(20) - 1 (~4.9e8), so scores for wildly wrong predictions are
    lower bounds of the unclipped value.
    reduce: "sum" (the usual benchmark figure) or "mean" (comparable across set sizes).
    """
    if reduce not in ("sum", "mean"):
        raise ValueError(f"reduce must be 'sum' or 'mean', got {reduce!r}")
    t, p = _as_arrays(y_true, y_pred)
    d = np.clip(p - t, -NASA_CLIP, NASA_CLIP)
    s = np.where(d < 0, np.exp(-d / 13.0), np.exp(d / 10.0)) - 1.0
    return float(s.sum() if reduce == "sum" else s.mean())


def evaluate(y_true, y_pred) -> dict[str, float | int]:
    """All metrics in one dict: n, mae, rmse, r2, nasa_sum, nasa_mean."""
    t, p = _as_arrays(y_true, y_pred)
    return {
        "n": int(t.size),
        "mae": mae(t, p),
        "rmse": rmse(t, p),
        "r2": r2(t, p),
        "nasa_sum": nasa_score(t, p, "sum"),
        "nasa_mean": nasa_score(t, p, "mean"),
    }


# (label, lower, upper): a row belongs to a band if lower < true RUL <= upper.
RUL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("0-50", -np.inf, 50), ("51-125", 50, 125), (">125", 125, np.inf),
)


def band_metrics(y_true, y_pred, bands=RUL_BANDS) -> list[dict[str, float | int | str]]:
    """Per true-RUL band: row count, RMSE and mean signed error (pred - true; > 0 = late).

    Empty bands get n = 0 and NaN metrics.
    """
    t, p = _as_arrays(y_true, y_pred)
    out = []
    for label, lo, hi in bands:
        m = (t > lo) & (t <= hi)
        n = int(m.sum())
        out.append({"band": label, "n": n,
                    "rmse": rmse(t[m], p[m]) if n else float("nan"),
                    "mean_signed_error": float(np.mean(p[m] - t[m])) if n else float("nan")})
    return out
