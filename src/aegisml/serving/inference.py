"""Single-engine RUL inference from raw cycle history, using a saved model bundle.

Features are built with the same `build_features` + `FeatureConfig` stored in the bundle's
metadata, and the resulting columns must equal the bundle's feature list exactly. Every feature
at cycle t uses only rows with cycle <= t, so predicting every row of one feature frame
(`predict_all_cycles`) equals calling `predict_history` on each prefix of the history.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..bundle import load_bundle as _load_model_and_meta
from ..data.load import SENSOR_COLS, SETTING_COLS
from ..features import FeatureConfig, build_features, feature_columns

INPUT_COLUMNS = ["cycle", *SETTING_COLS, *SENSOR_COLS]  # one request row; unit_id is implied
RANGE_COLUMNS = INPUT_COLUMNS  # columns checked against the training range
INPUT_RANGES_FILE = "input_ranges.json"
EARLY_LIFE_CYCLES = 80
_ENGINE_ID = 0  # placeholder unit_id for a single-engine request


class InputError(ValueError):
    """The request history is invalid (missing columns, non-finite values, duplicate cycles...)."""


@dataclass(frozen=True)
class Bundle:
    path: Path
    model_id: str
    model: object
    meta: dict
    cfg: FeatureConfig
    features: list[str]
    input_ranges: dict[str, dict[str, float]] | None  # column -> {"min", "max"}

    @property
    def short_history_cycles(self) -> int:
        """Below this many rows the longest rolling window is not yet full."""
        return max(self.cfg.windows)


@dataclass(frozen=True)
class Prediction:
    predicted_rul: float
    cycles_used: int
    last_cycle: int
    warnings: list[str]


def load_bundle(path: str | Path) -> Bundle:
    """Load model.joblib, metadata.json and (if present) input_ranges.json from a bundle folder."""
    path = Path(path).resolve()
    model, meta = _load_model_and_meta(path)
    fc = meta["feature_config"]
    cfg = FeatureConfig(sensors=list(fc["sensors"]), lags=tuple(fc["lags"]),
                        windows=tuple(fc["windows"]), include_cycle=bool(fc["include_cycle"]),
                        version=fc["version"])
    ranges_file = path / INPUT_RANGES_FILE
    ranges = None
    if ranges_file.exists():
        ranges = json.loads(ranges_file.read_text(encoding="utf-8"))["columns"]
    return Bundle(path=path, model_id=path.name, model=model, meta=meta, cfg=cfg,
                  features=list(meta["features"]), input_ranges=ranges)


def validate_history(rows: pd.DataFrame) -> pd.DataFrame:
    """Check one engine's raw history and return it sorted by cycle with a unit_id column.

    Required columns: cycle, setting_1..3, sensor_1..21. A unit_id column is optional but must
    hold a single engine if given. Values must be finite, cycles integer, >= 1 and unique.
    """
    if rows is None or len(rows) == 0:
        raise InputError("history is empty")
    cols = set(rows.columns)
    missing = [c for c in INPUT_COLUMNS if c not in cols]
    extra = sorted(cols - set(INPUT_COLUMNS) - {"unit_id"})
    if missing:
        raise InputError(f"missing columns: {missing}")
    if extra:
        raise InputError(f"unexpected columns: {extra}")
    if "unit_id" in cols and rows["unit_id"].nunique() != 1:
        raise InputError("history must contain exactly one engine (one unit_id)")
    try:
        values = rows[INPUT_COLUMNS].to_numpy(dtype=float)
    except (TypeError, ValueError) as e:
        raise InputError(f"non-numeric values in history: {e}") from None
    if not np.isfinite(values).all():
        bad = [c for c, ok in zip(INPUT_COLUMNS, np.isfinite(values).all(axis=0)) if not ok]
        raise InputError(f"missing or non-finite values in columns: {bad}")
    cycle = values[:, 0]
    if not (cycle == np.round(cycle)).all() or (cycle < 1).any():
        raise InputError("cycle must be an integer >= 1")
    df = pd.DataFrame(values, columns=INPUT_COLUMNS)
    df["cycle"] = df["cycle"].astype(int)
    dup = df["cycle"][df["cycle"].duplicated()].unique().tolist()
    if dup:
        raise InputError(f"duplicate cycles: {sorted(dup)[:10]}")
    df.insert(0, "unit_id", _ENGINE_ID)
    return df.sort_values("cycle").reset_index(drop=True)


def _features(bundle: Bundle, hist: pd.DataFrame) -> pd.DataFrame:
    frame = build_features(hist, bundle.cfg)
    got = feature_columns(frame)
    if got != bundle.features:
        missing = sorted(set(bundle.features) - set(got))
        extra = sorted(set(got) - set(bundle.features))
        raise RuntimeError(f"feature mismatch with bundle {bundle.model_id}: missing={missing[:5]} "
                           f"extra={extra[:5]} (same set, different order: {not missing and not extra})")
    return frame


def history_warnings(bundle: Bundle, hist: pd.DataFrame) -> list[str]:
    """Warnings for a validated, sorted history (see docs/api.md)."""
    out = []
    n, last = len(hist), int(hist["cycle"].iloc[-1])
    short = bundle.short_history_cycles
    if n < short:
        out.append(f"short history: {n} cycles < {short} (rolling features partly undefined)")
    if last < EARLY_LIFE_CYCLES:
        out.append(f"early in engine life: {last} cycles observed; on the FD001 test set the largest "
                   f"over-estimates came from engines observed for under {EARLY_LIFE_CYCLES} cycles "
                   f"(see reports/FD001_test_results.md)")
    gaps = int((hist["cycle"].diff().dropna() > 1).sum())
    if gaps:
        out.append(f"non-consecutive cycles: {gaps} gap(s) in the cycle sequence; lag and rolling "
                   f"features treat the given rows as consecutive")
    if bundle.input_ranges:
        for c in RANGE_COLUMNS:
            r = bundle.input_ranges.get(c)
            if r is not None and ((hist[c] < r["min"]).any() or (hist[c] > r["max"]).any()):
                out.append(f"out of training range: {c}")
    return out


def predict_history(bundle: Bundle, rows: pd.DataFrame) -> Prediction:
    """Predict RUL at the last observed cycle of one engine's history (clipped at >= 0)."""
    hist = validate_history(rows)
    frame = _features(bundle, hist)
    pred = float(np.clip(bundle.model.predict(frame[bundle.features].iloc[[-1]]), 0, None)[0])
    return Prediction(predicted_rul=pred, cycles_used=len(hist),
                      last_cycle=int(hist["cycle"].iloc[-1]), warnings=history_warnings(bundle, hist))


def predict_all_cycles(bundle: Bundle, rows: pd.DataFrame) -> pd.DataFrame:
    """Prediction at every cycle using only history up to that cycle: columns cycle, predicted_rul.

    Vectorised: features are built once and every row is predicted. Because features are
    causal, row t equals predict_history on the rows with cycle <= t.
    """
    hist = validate_history(rows)
    frame = _features(bundle, hist)
    pred = np.clip(bundle.model.predict(frame[bundle.features]), 0, None)
    return pd.DataFrame({"cycle": frame["cycle"].to_numpy(dtype=int), "predicted_rul": pred})
