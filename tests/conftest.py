from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aegisml.data.load import COLUMNS


def make_traj(lengths, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for unit, n in enumerate(lengths, start=1):
        for cyc in range(1, n + 1):
            rows.append([unit, cyc, *rng.normal(size=3), *rng.normal(500, 5, size=21)])
    return pd.DataFrame(rows, columns=COLUMNS).astype({"unit_id": int, "cycle": int})


def write_txt(df, path):
    # Mimic the raw format: space-separated, no header, trailing space.
    path.write_text("\n".join(" ".join(f"{v:g}" for v in row) + " " for row in df.to_numpy()) + "\n")


@pytest.fixture
def raw_dir(tmp_path):
    write_txt(make_traj([5, 7, 4]), tmp_path / "train_FD001.txt")
    write_txt(make_traj([3, 2], seed=1), tmp_path / "test_FD001.txt")
    (tmp_path / "RUL_FD001.txt").write_text("112 \n98 \n")
    return tmp_path


RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def pytest_collection_modifyitems(config, items):
    """Skip tests marked `data` when the raw FD001 files are not present (e.g. in CI)."""
    if (RAW_DIR / "train_FD001.txt").exists():
        return
    skip = pytest.mark.skip(reason="raw C-MAPSS files not found in data/raw")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
