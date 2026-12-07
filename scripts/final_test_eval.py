"""One-off evaluation of one or more saved model bundles on the official test engines.

The test set is for final, reported numbers only; never use it to choose or tune models.
This script refuses to run without --confirm. All inputs are validated before any prediction,
and the run is appended to reports/test_runs.json (before reports are written) so repeated use
of the test set is visible. Model roles (headline / serving) come from a roles file written
before the test set was used; they are only labels here.

Usage:  python scripts/final_test_eval.py --artifact artifacts/A artifacts/B ... --confirm
Outputs (reports dir): <subset>_test_results.{csv,md}, <subset>_test_bands.csv,
<subset>_test_predictions.csv, figures/<subset>_test_scatter_<candidate>.png, test_runs.json
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegisml.bundle import candidate_name, load_bundle  # noqa: E402
from aegisml.holdout import (  # noqa: E402
    ROLE_LABELS, append_run, band_table, check_headline, check_inputs, load_roles, plot_scatter,
    predict_frame, read_runs, results_table, worst_engines, write_markdown,
)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", nargs="+", required=True, help="one or more bundle directories")
    ap.add_argument("--confirm", action="store_true", help="required: acknowledge this uses the test set")
    ap.add_argument("--test-csv", help="default: data/processed/<subset>_test_features.csv")
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--roles", help="default: configs/<subset>_model_roles.json")
    return ap.parse_args(argv)


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def main(argv=None) -> None:
    args = parse_args(argv)
    if not args.confirm:
        raise SystemExit("Refusing to run: this evaluates on the held-out test set. "
                         "Re-run with --confirm once the model choice is final.")

    bundles = [(Path(a).resolve(), *load_bundle(Path(a))) for a in args.artifact]
    subset = bundles[0][2]["subset"]
    test_csv = Path(args.test_csv or ROOT / "data" / "processed" / f"{subset}_test_features.csv")
    roles_file = Path(args.roles or ROOT / "configs" / f"{subset}_model_roles.json")
    reports = Path(args.reports_dir)
    test = pd.read_csv(test_csv)
    roles = load_roles(roles_file)
    try:
        check_inputs(bundles, test)
        check_headline(bundles, roles)
    except ValueError as e:
        raise SystemExit(f"input check failed, nothing evaluated: {e}")
    if not roles:
        print(f"note: no roles file at {_rel(roles_file)}; models are not marked")

    log = reports / "test_runs.json"
    runs = read_runs(log)
    if runs:
        print(f"WARNING: the test set has already been evaluated {len(runs)} time(s). See {_rel(log)}.")

    preds = predict_frame(bundles, test)
    artifacts = {candidate_name(m): _rel(p) for p, _, m in bundles}
    results = results_table(preds, artifacts, roles)
    bands = band_table(preds)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    append_run(log, runs, {"timestamp": timestamp, "subset": subset, "artifacts": list(artifacts.values()),
                           "roles": roles, "results": results.to_dict(orient="records")})

    (reports / "figures").mkdir(parents=True, exist_ok=True)
    results.to_csv(reports / f"{subset}_test_results.csv", index=False)
    bands.to_csv(reports / f"{subset}_test_bands.csv", index=False)
    preds.to_csv(reports / f"{subset}_test_predictions.csv", index=False)
    for cand, g in preds.groupby("candidate", sort=False):
        plot_scatter(g["y_true"].to_numpy(), g["y_pred"].to_numpy(),
                     f"{subset} test - {cand}" + (f" [{roles[cand]}]" if cand in roles else ""),
                     reports / "figures" / f"{subset}_test_scatter_{cand}.png")
    serving = next((c for c, r in roles.items() if ROLE_LABELS["serving"] in r and c in artifacts), None)
    worst = worst_engines(preds, serving) if serving else None
    info = {"subset": subset, "timestamp": timestamp, "run_number": len(runs) + 1, "log": _rel(log),
            "n_engines": int(test["unit_id"].nunique()), "roles_file": _rel(roles_file)}
    write_markdown(results, bands, worst, serving, info, reports / f"{subset}_test_results.md")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(results.to_string(index=False))
        print("\n" + bands.to_string(index=False))
        if worst is not None:
            print(f"\n10 worst engines for serving model {serving}:")
            print(worst[["unit_id", "cycle", "y_true", "y_pred", "error"]].to_string(index=False))
    print(f"\nrun {len(runs) + 1} logged in {_rel(log)}; wrote {_rel(reports / f'{subset}_test_results.md')}")


if __name__ == "__main__":
    main()
