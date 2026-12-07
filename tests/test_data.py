import pytest
from conftest import make_traj

from aegisml.data.load import SchemaError, load_subset, validate_trajectories
from aegisml.labels import add_train_rul, test_last_rows


def test_load_subset_shapes(raw_dir):
    train, test, rul = load_subset(raw_dir, "FD001")
    assert train.shape == (16, 26)
    assert test["unit_id"].nunique() == 2
    assert rul.loc[1] == 112 and rul.loc[2] == 98


def test_train_rul_counts_down_to_zero(raw_dir):
    train, _, _ = load_subset(raw_dir, "FD001")
    lab = add_train_rul(train)
    for _, g in lab.groupby("unit_id"):
        assert g["rul"].iloc[-1] == 0
        assert (g["rul"].diff().dropna() == -1).all()


def test_rul_cap(raw_dir):
    train, _, _ = load_subset(raw_dir, "FD001")
    assert add_train_rul(train, cap=3)["rul"].max() == 3


def test_test_target_is_terminal_rul(raw_dir):
    _, test, rul = load_subset(raw_dir, "FD001")
    last = test_last_rows(test, rul).set_index("unit_id")
    assert last.loc[1, "cycle"] == 3
    assert last.loc[1, "rul"] == 112


def test_duplicate_keys_rejected():
    df = make_traj([3])
    df.loc[2, "cycle"] = 2
    with pytest.raises(SchemaError):
        validate_trajectories(df)


def test_rul_row_mismatch_rejected(raw_dir):
    (raw_dir / "RUL_FD001.txt").write_text("10\n")
    with pytest.raises(SchemaError):
        load_subset(raw_dir, "FD001")
