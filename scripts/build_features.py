"""Build leakage-safe features for one subset.

Order matters: split engines -> choose sensors on training engines only -> build per-engine features.
The official test set gets features too, but only its last observed row per engine is kept as the
evaluation row, with the provided terminal RUL. It is not looked at until final evaluation.

Usage:  python scripts/build_features.py --subset FD001 [--val-fraction 0.2 --seed 42]
Outputs in data/processed/: <subset>_trainval_features.csv, <subset>_test_features.csv,
<subset>_split.json, <subset>_feature_config.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegisml.data.load import load_subset  # noqa: E402
from aegisml.features import FeatureConfig, build_features, feature_columns, select_sensors  # noqa: E402
from aegisml.labels import add_train_rul, test_last_rows  # noqa: E402
from aegisml.splits import assign_partition, split_engines  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train, test, test_rul = load_subset(args.raw_dir, args.subset)
    train = add_train_rul(train)  # uncapped; any cap is applied at model time

    train_ids, val_ids = split_engines(train["unit_id"], args.val_fraction, args.seed)
    train = assign_partition(train, train_ids, val_ids)

    cfg = FeatureConfig(sensors=select_sensors(train[train["partition"] == "train"]))
    trainval = build_features(train, cfg)

    test_feats = build_features(test, cfg)
    last = test_last_rows(test, test_rul)[["unit_id", "cycle", "rul"]]
    test_eval = last.merge(test_feats, on=["unit_id", "cycle"], how="left", validate="one_to_one")

    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    trainval.to_csv(out / f"{args.subset}_trainval_features.csv", index=False)
    test_eval.to_csv(out / f"{args.subset}_test_features.csv", index=False)
    (out / f"{args.subset}_split.json").write_text(json.dumps({
        "seed": args.seed, "val_fraction": args.val_fraction,
        "train_engines": train_ids.tolist(), "val_engines": val_ids.tolist(),
    }, indent=2))
    (out / f"{args.subset}_feature_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    n_feat = len(feature_columns(trainval))
    summary = {
        "subset": args.subset,
        "train_engines": len(train_ids), "val_engines": len(val_ids),
        "train_rows": int((trainval["partition"] == "train").sum()),
        "val_rows": int((trainval["partition"] == "val").sum()),
        "test_eval_rows": int(len(test_eval)),
        "sensors_used": cfg.sensors,
        "n_features": n_feat,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
