"""Leakage-safe per-engine features: only the current and earlier cycles of the same engine are used.

Every feature at (unit_id, cycle=t) depends only on rows of that engine with cycle <= t.
Column selection is fitted on training engines only (see `select_sensors`).
Scaling is not done here; it belongs to the model pipeline and is fitted on training engines.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import pandas as pd

from .data.audit import near_constant_columns
from .data.load import SENSOR_COLS
from .splits import assign_partition


@dataclass
class FeatureConfig:
    sensors: list[str] = field(default_factory=list)
    lags: tuple[int, ...] = (1, 2, 3)
    windows: tuple[int, ...] = (5, 10, 20)
    include_cycle: bool = True
    version: str = "v1"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lags"], d["windows"] = list(self.lags), list(self.windows)
        return d


def select_sensors(train_part: pd.DataFrame) -> list[str]:
    """Keep sensors that are not effectively constant on the training engines."""
    dropped = set(near_constant_columns(train_part))
    return [c for c in SENSOR_COLS if c not in dropped]


def build_features(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Return identifier columns plus engineered features, one row per input row, original order kept."""
    if not cfg.sensors:
        raise ValueError("FeatureConfig.sensors is empty; call select_sensors on training engines first")
    df = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    g = df.groupby("unit_id", sort=False)
    cols: dict[str, pd.Series] = {}
    for s in cfg.sensors:
        x = df[s]
        cols[s] = x
        for k in cfg.lags:
            cols[f"{s}_lag{k}"] = g[s].shift(k)
        cols[f"{s}_diff1"] = x - g[s].shift(1)
        for w in cfg.windows:
            roll = g[s].rolling(window=w, min_periods=1)
            cols[f"{s}_mean{w}"] = roll.mean().reset_index(level=0, drop=True)
            cols[f"{s}_std{w}"] = roll.std(ddof=0).reset_index(level=0, drop=True)
            # Trailing slope over the window: (x_t - x_{t-w+1}) / (w-1), using only available history.
            first = g[s].shift(w - 1)
            cols[f"{s}_slope{w}"] = (x - first) / (w - 1)
    feats = pd.DataFrame(cols, index=df.index)
    keep = ["unit_id", "cycle"] + [c for c in ("rul", "partition") if c in df.columns]
    out = pd.concat([df[keep], feats], axis=1)
    if cfg.include_cycle:
        out["age_cycle"] = df["cycle"]
    return out


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Model input columns: everything except identifiers, target and partition."""
    return [c for c in frame.columns if c not in ("unit_id", "cycle", "rul", "partition")]


def build_fold_features(
    labelled: pd.DataFrame, train_ids, val_ids, base: FeatureConfig | None = None
) -> tuple[pd.DataFrame, FeatureConfig]:
    """Partition by engine, select sensors on the training engines only, then build features.

    `labelled` is raw trajectories with a 'rul' column. Pass val_ids=[] to use every engine for
    training (final refit). Returns (feature frame with 'partition', fitted FeatureConfig).
    """
    df = assign_partition(labelled, train_ids, val_ids)
    cfg = replace(base or FeatureConfig(), sensors=select_sensors(df[df["partition"] == "train"]))
    return build_features(df, cfg), cfg
