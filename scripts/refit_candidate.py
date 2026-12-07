"""Refit one cross-validated candidate on all training engines, the same way cv_select.py refits
the rule-selected one (aegisml.bundle.refit_and_save: sensor selection on all engines, same seed,
same metadata layout). Use it for candidates other than the rule's pick, e.g. a post-hoc serving
model or extra test-set contenders. Reads only data/raw/train_<subset>.txt and the CV reports.

The CV record in the metadata is rebuilt from reports/<subset>_cv_results.csv and the deterministic
fold assignment, and checked against the rule-selected bundle's metadata when that bundle exists.
Existing bundles are never overwritten unless --overwrite is given.

Usage:  python scripts/refit_candidate.py --subset FD001 --candidate lightgbm_none
Output: artifacts/<subset>_<candidate>_cv/{model.joblib, metadata.json}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegisml.bundle import cv_metadata, parse_candidate, refit_and_save  # noqa: E402
from aegisml.data.load import load_trajectories  # noqa: E402
from aegisml.labels import add_train_rul  # noqa: E402
from aegisml.selection import select_candidate  # noqa: E402
from aegisml.splits import engine_kfold  # noqa: E402


def check_against_rule_bundle(art_root: Path, subset: str, choice: dict, folds) -> str:
    """Compare the rebuilt CV record with the rule-selected bundle's stored one (read-only)."""
    path = art_root / f"{subset}_{choice['selected']}_cv" / "metadata.json"
    if not path.exists():
        return f"note: {path} not found; CV record not cross-checked"
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored["selection"]["selected"] != choice["selected"]:
        raise SystemExit(f"rule pick mismatch: stored {stored['selection']['selected']}, "
                         f"rebuilt {choice['selected']}")
    if [f["val_engines"] for f in stored["cv"]["folds"]] != [v.tolist() for _, v in folds]:
        raise SystemExit("fold assignment differs from the rule-selected bundle; check --seed / --n-splits")
    return f"CV record matches {path.parent.name} (rule pick {choice['selected']}, same folds)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--candidate", required=True, help="<model>_<cap>, e.g. lightgbm_none")
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--artifacts-dir", default=str(ROOT / "artifacts"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--cut-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-cuts", type=int, default=5)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    model_name, cap = parse_candidate(args.candidate)
    # round_trip: the default parser can be off by one ulp, which would alter the stored CV summary.
    summary = pd.read_csv(ROOT / "reports" / f"{args.subset}_cv_results.csv", float_precision="round_trip")
    if args.candidate not in set(summary["candidate"]):
        raise SystemExit(f"{args.candidate} is not in the CV results; run cv_select.py with it first")
    choice = select_candidate(summary)

    labelled = add_train_rul(load_trajectories(Path(args.raw_dir) / f"train_{args.subset}.txt"))
    folds = engine_kfold(labelled["unit_id"], args.n_splits, args.seed)
    art_root = Path(args.artifacts_dir)
    print(check_against_rule_bundle(ROOT / "artifacts", args.subset, choice, folds))

    meta = cv_metadata(summary, folds, choice, args.candidate, args.n_splits, args.seed,
                       args.cut_seeds, args.n_cuts)
    meta["refit_by"] = "scripts/refit_candidate.py"
    out = refit_and_save(labelled, model_name, cap, args.seed, args.subset,
                         art_root / f"{args.subset}_{args.candidate}_cv", meta, args.overwrite)
    saved = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "candidate": args.candidate, "selected_by_rule": saved["selected_by_rule"],
        "rule_pick": choice["selected"], "artifact": str(out),
        "trained_on": saved["trained_on"], "n_features": len(saved["features"]),
        "sensors": saved["feature_config"]["sensors"],
        "cv_trunc_rmse_mean": saved["cv"]["candidate_row"]["trunc_rmse_mean"],
        "trained_at": saved["trained_at"],
    }, indent=2))


if __name__ == "__main__":
    main()
