"""Validate raw C-MAPSS files and write data/processed/<subset>_audit.json and manifest.json.

Usage (from the project root, venv active):  python scripts/audit_data.py --subset FD001
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegisml.data.audit import manifest, near_constant_columns, summarize  # noqa: E402
from aegisml.data.load import load_subset  # noqa: E402
from aegisml.labels import add_train_rul  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    args = ap.parse_args()

    train, test, test_rul = load_subset(args.raw_dir, args.subset)
    labelled = add_train_rul(train)
    steps = labelled.groupby("unit_id")["rul"].diff().dropna()
    if not (steps == -1).all():
        raise SystemExit("training RUL does not decrease by one per cycle")

    report = {
        "subset": args.subset,
        "train": summarize(train),
        "test": summarize(test),
        "test_rul": {"engines": int(len(test_rul)), "min": int(test_rul.min()), "max": int(test_rul.max())},
        "near_constant_train_columns": near_constant_columns(train),
    }
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.subset}_audit.json").write_text(json.dumps(report, indent=2))
    (out / "manifest.json").write_text(json.dumps(manifest(Path(args.raw_dir)), indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
