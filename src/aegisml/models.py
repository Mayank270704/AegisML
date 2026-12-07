"""Model factory for RUL regression: a mean baseline, a linear model and two tree ensembles.

Every model is a single sklearn-compatible estimator. Imputation and scaling live inside the
pipeline, so they are fitted only on the rows passed to .fit() (the training engines).
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ("mean", "ridge", "random_forest", "lightgbm")
N_JOBS = 2  # CPU-friendly default for an 8 GB laptop


def _mean(seed: int) -> BaseEstimator:
    # Predicts the training-target mean; ignores X, so NaNs in features are harmless.
    return DummyRegressor(strategy="mean")


def _ridge(seed: int) -> BaseEstimator:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])


def _random_forest(seed: int) -> BaseEstimator:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, max_features=0.5,
            n_jobs=N_JOBS, random_state=seed,
        )),
    ])


def _lightgbm(seed: int) -> BaseEstimator:
    # LightGBM handles NaN natively, so no imputer.
    return LGBMRegressor(
        n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        n_jobs=N_JOBS, random_state=seed, verbose=-1,
    )


_FACTORIES = {"mean": _mean, "ridge": _ridge, "random_forest": _random_forest, "lightgbm": _lightgbm}


def make_model(name: str, seed: int = 42) -> BaseEstimator:
    """Return a fresh, unfitted estimator for one of MODEL_NAMES."""
    if name not in _FACTORIES:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return _FACTORIES[name](seed)


def cap_label(cap: int | None) -> str:
    """'none' for an uncapped target, else the cap as text (used in names and reports)."""
    return "none" if cap is None else str(cap)


def cap_target(y: pd.Series, cap: int | None) -> pd.Series:
    """Training target: true RUL, optionally clipped from above at `cap`."""
    return y if cap is None else y.clip(upper=cap)


def pickled_size_mb(model: BaseEstimator) -> float:
    """Size of the pickled estimator in MB (10**6 bytes)."""
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / 1e6


def fit_predict(
    name: str, seed: int, X_train: pd.DataFrame, y_train: pd.Series, X_eval: pd.DataFrame
) -> tuple[BaseEstimator, np.ndarray, float, float]:
    """Fit a fresh model on training rows only; predict X_eval clipped at >= 0.

    Returns (fitted model, predictions, fit seconds, predict seconds).
    """
    model = make_model(name, seed)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = np.clip(model.predict(X_eval), 0, None)
    return model, pred, fit_s, time.perf_counter() - t0
