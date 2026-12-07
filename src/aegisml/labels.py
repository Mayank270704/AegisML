"""RUL label construction. Training trajectories run to failure; test ones are truncated."""
from __future__ import annotations

import pandas as pd


def add_train_rul(train: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """RUL = last cycle of the engine - current cycle. Optional cap is an experimental choice."""
    out = train.copy()
    out["rul"] = out.groupby("unit_id")["cycle"].transform("max") - out["cycle"]
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


def test_last_rows(test: pd.DataFrame, test_rul: pd.Series) -> pd.DataFrame:
    """Final observed row per test engine, with its provided terminal RUL as the target."""
    last = test.sort_values(["unit_id", "cycle"]).groupby("unit_id").tail(1).set_index("unit_id")
    last["rul"] = test_rul.reindex(last.index)
    if last["rul"].isna().any():
        raise ValueError("test engines without a matching RUL row")
    return last.reset_index()


test_last_rows.__test__ = False  # not a pytest test despite the name
