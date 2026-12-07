"""Load and validate C-MAPSS files (train_FDxxx.txt, test_FDxxx.txt, RUL_FDxxx.txt)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit_id", "cycle", *SETTING_COLS, *SENSOR_COLS]
SUBSETS = ("FD001", "FD002", "FD003", "FD004")


class SchemaError(ValueError):
    """Raised when a raw file does not match the expected C-MAPSS layout."""


def _read_whitespace(path: Path) -> pd.DataFrame:
    # Files have no header and often a trailing space, which yields empty columns.
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    return df.dropna(axis=1, how="all")


def validate_trajectories(df: pd.DataFrame, name: str = "frame") -> None:
    """Check the 26-column schema, finiteness, unique keys and strictly increasing cycles."""
    if list(df.columns) != COLUMNS:
        raise SchemaError(f"{name}: expected {len(COLUMNS)} named columns, got {df.shape[1]}")
    values = df[COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise SchemaError(f"{name}: contains missing or non-finite values")
    if df.duplicated(["unit_id", "cycle"]).any():
        raise SchemaError(f"{name}: duplicate (unit_id, cycle) keys")
    increasing = df.groupby("unit_id", sort=False)["cycle"].apply(lambda c: c.is_monotonic_increasing)
    if not increasing.all():
        bad = increasing[~increasing].index.tolist()[:5]
        raise SchemaError(f"{name}: cycles not increasing for units {bad}")


def load_trajectories(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = _read_whitespace(path)
    if df.shape[1] != len(COLUMNS):
        raise SchemaError(f"{path.name}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    df[["unit_id", "cycle"]] = df[["unit_id", "cycle"]].astype(int)
    validate_trajectories(df, path.name)
    return df


def load_test_rul(path: str | Path) -> pd.Series:
    """Terminal RUL for each test engine, indexed by unit_id (1-based, file order)."""
    path = Path(path)
    df = _read_whitespace(path)
    if df.shape[1] != 1:
        raise SchemaError(f"{path.name}: expected 1 column, got {df.shape[1]}")
    rul = df.iloc[:, 0].astype(int)
    rul.index = pd.RangeIndex(1, len(rul) + 1, name="unit_id")
    return rul.rename("rul")


def load_subset(raw_dir: str | Path, subset: str = "FD001"):
    """Return (train, test, test_rul) for one FD subset, cross-checking test engines against RUL rows."""
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}")
    raw_dir = Path(raw_dir)
    train = load_trajectories(raw_dir / f"train_{subset}.txt")
    test = load_trajectories(raw_dir / f"test_{subset}.txt")
    test_rul = load_test_rul(raw_dir / f"RUL_{subset}.txt")
    if test["unit_id"].nunique() != len(test_rul):
        raise SchemaError(
            f"{subset}: {test['unit_id'].nunique()} test engines but {len(test_rul)} RUL rows"
        )
    return train, test, test_rul
