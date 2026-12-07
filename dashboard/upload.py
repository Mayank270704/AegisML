"""Parse an uploaded single-engine CSV into the row format expected by POST /predict/rul."""

from __future__ import annotations

import json
from typing import IO, Any

import pandas as pd

ID_COLUMN = "unit_id"
SETTING_COLUMNS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
ROW_COLUMNS = ["cycle", *SETTING_COLUMNS, *SENSOR_COLUMNS]  # 25 fields sent to the API
CSV_COLUMNS = [ID_COLUMN, *ROW_COLUMNS]  # 26 columns, C-MAPSS order


class UploadError(ValueError):
    """The uploaded file does not describe a single engine in the expected schema."""


def parse_engine_csv(source: str | IO[Any]) -> list[dict[str, float]]:
    """Validate a CSV with a header row and return history rows sorted by cycle.

    ``unit_id`` is accepted (and must hold a single value) but is not sent; the
    other 25 columns are required, numeric and complete.
    """
    try:
        df = pd.read_csv(source)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise UploadError(f"Could not read CSV: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in ROW_COLUMNS if c not in df.columns]
    if missing:
        raise UploadError(f"Missing columns: {', '.join(missing)}. Expected: {', '.join(CSV_COLUMNS)}")
    unexpected = [c for c in df.columns if c not in CSV_COLUMNS]
    if unexpected:
        raise UploadError(f"Unexpected columns: {', '.join(unexpected)}")
    if df.empty:
        raise UploadError("The CSV has a header but no rows")
    if ID_COLUMN in df.columns and df[ID_COLUMN].nunique(dropna=False) > 1:
        raise UploadError(f"The CSV contains several engines ({ID_COLUMN} values differ); upload one engine")

    rows = df[ROW_COLUMNS].apply(pd.to_numeric, errors="coerce")
    bad = [c for c in ROW_COLUMNS if rows[c].isna().any()]
    if bad:
        raise UploadError(f"Missing or non-numeric values in: {', '.join(bad)}")
    if (rows["cycle"] % 1 != 0).any():
        raise UploadError("'cycle' must contain whole numbers")
    rows["cycle"] = rows["cycle"].astype(int)
    if rows["cycle"].duplicated().any():
        raise UploadError("'cycle' contains duplicate values")
    rows = rows.sort_values("cycle", kind="stable").reset_index(drop=True)
    # Round-trip through JSON so every value is a plain Python int/float.
    return json.loads(rows.to_json(orient="records", double_precision=15))
