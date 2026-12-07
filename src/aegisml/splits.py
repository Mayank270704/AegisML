"""Engine-disjoint train/validation split. The unit of independence is the engine, not the row."""
from __future__ import annotations

import numpy as np
import pandas as pd


def split_engines(
    unit_ids, val_fraction: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle unique engine IDs with a fixed seed and return (train_ids, val_ids), both sorted."""
    ids = np.unique(np.asarray(unit_ids))
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    n_val = max(1, int(round(len(ids) * val_fraction)))
    if n_val >= len(ids):
        raise ValueError("not enough engines for a train/validation split")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(ids)
    return np.sort(shuffled[n_val:]), np.sort(shuffled[:n_val])


def assign_partition(df: pd.DataFrame, train_ids, val_ids) -> pd.DataFrame:
    """Add a 'partition' column ('train' / 'val'). Fails if any engine is in both or neither."""
    train_ids, val_ids = set(train_ids), set(val_ids)
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f"engines in both partitions: {sorted(overlap)[:5]}")
    missing = set(df["unit_id"].unique()) - train_ids - val_ids
    if missing:
        raise ValueError(f"engines in no partition: {sorted(missing)[:5]}")
    out = df.copy()
    out["partition"] = np.where(out["unit_id"].isin(val_ids), "val", "train")
    return out


def check_partitions_disjoint(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (train_ids, val_ids) from a 'partition' column; raise if any engine is in both.

    Also fails if either partition is empty or a partition label is unknown.
    """
    labels = set(df["partition"].unique())
    if not labels <= {"train", "val"}:
        raise ValueError(f"unknown partition labels: {sorted(labels - {'train', 'val'})}")
    train_ids = np.sort(df.loc[df["partition"] == "train", "unit_id"].unique())
    val_ids = np.sort(df.loc[df["partition"] == "val", "unit_id"].unique())
    if len(train_ids) == 0 or len(val_ids) == 0:
        raise ValueError("train and val partitions must both be non-empty")
    overlap = np.intersect1d(train_ids, val_ids)
    if overlap.size:
        raise ValueError(f"engines in both partitions: {overlap[:5].tolist()}")
    return train_ids, val_ids


def sample_cut_rows(df: pd.DataFrame, n_cuts: int = 5, seed: int = 42) -> np.ndarray:
    """Index labels of `n_cuts` randomly chosen rows per engine, mimicking truncated test engines.

    Cut cycles are drawn uniformly without replacement from each engine's observed cycles
    (all of them if the engine has fewer than n_cuts). Engines are visited in sorted order so
    the draw is reproducible for a given seed. Returns labels sorted by (unit_id, cycle).
    """
    if n_cuts < 1:
        raise ValueError("n_cuts must be >= 1")
    rng = np.random.default_rng(seed)
    picked: list[np.ndarray] = []
    for _, g in df.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=True):
        k = min(n_cuts, len(g))
        pos = np.sort(rng.choice(len(g), size=k, replace=False))  # g is in cycle order
        picked.append(g.index.to_numpy()[pos])
    return np.concatenate(picked)


def engine_kfold(unit_ids, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Engine-grouped K-fold with a seeded shuffle: [(train_ids, val_ids), ...], each sorted.

    Unique engine IDs are permuted with `seed` and cut into `n_splits` near-equal groups;
    each group is the validation set of one fold. Every engine is validated exactly once.
    """
    ids = np.unique(np.asarray(unit_ids))
    if not 2 <= n_splits <= len(ids):
        raise ValueError(f"n_splits must be between 2 and the number of engines ({len(ids)})")
    groups = np.array_split(np.random.default_rng(seed).permutation(ids), n_splits)
    return [(np.sort(np.setdiff1d(ids, g)), np.sort(g)) for g in groups]
