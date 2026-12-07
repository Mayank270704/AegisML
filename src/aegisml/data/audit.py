"""Data audit: per-file summary, near-constant columns and a dataset manifest with checksums."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .load import SENSOR_COLS, SETTING_COLS


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(df: pd.DataFrame) -> dict:
    lengths = df.groupby("unit_id")["cycle"].max()
    return {
        "rows": int(len(df)),
        "engines": int(df["unit_id"].nunique()),
        "cycles_min": int(lengths.min()),
        "cycles_median": float(lengths.median()),
        "cycles_max": int(lengths.max()),
    }


def near_constant_columns(df: pd.DataFrame, max_unique: int = 2, rel_tol: float = 1e-6) -> list[str]:
    """Columns that are effectively constant. Report these; don't drop silently.

    A relative-std rule alone is misleading: sensors with large means (e.g. ~2388) and small
    but informative variation get flagged. So flag only columns with at most `max_unique`
    distinct values or a numerically zero spread.
    """
    cols = []
    for c in SETTING_COLS + SENSOR_COLS:
        s = df[c]
        scale = max(abs(s.mean()), 1.0)
        if s.nunique() <= max_unique or s.std(ddof=0) / scale < rel_tol:
            cols.append(c)
    return cols


def manifest(raw_dir: Path) -> dict:
    files = sorted(Path(raw_dir).glob("*.txt"))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files},
    }
