"""Engine-grouped cross-validation over all training engines, and pre-registered model selection.

Reads only data/raw/train_<subset>.txt. The test files (test_*, RUL_*, *_test_features.csv) are
never opened here.

Per fold: sensors are re-selected on that fold's training engines, features are rebuilt, every
candidate (model x cap) is fitted on training engines only and scored against the TRUE uncapped
RUL on (a) all validation rows and (b) truncated cut rows: sample_cut_rows on the validation
engines, repeated for each cut seed. The selection rule (aegisml.selection.SELECTION_RULE) is
applied to the fold summary; the chosen candidate is refitted on all engines and saved.

Usage:  python scripts/cv_select.py --subset FD001 [--models mean ridge random_forest lightgbm]
        [--caps none 125] [--n-splits 5] [--seed 42] [--cut-seeds 0 1 2] [--n-cuts 5]
Outputs: reports/<subset>_cv_results.{csv,md}, reports/<subset>_cv_folds.csv,
reports/<subset>_cv_bands.csv, reports/figures/<subset>_cv_band_error.png,
artifacts/<subset>_<model>_<cap>_cv/{model.joblib, metadata.json}
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegisml.bundle import cv_metadata, refit_and_save  # noqa: E402
from aegisml.data.load import load_trajectories  # noqa: E402
from aegisml.features import build_fold_features, feature_columns  # noqa: E402
from aegisml.labels import add_train_rul  # noqa: E402
from aegisml.metrics import RUL_BANDS, band_metrics, evaluate  # noqa: E402
from aegisml.models import MODEL_NAMES, cap_label, cap_target, fit_predict, pickled_size_mb  # noqa: E402
from aegisml.selection import SELECTION_RULE, select_candidate, summarize_folds  # noqa: E402
from aegisml.splits import check_partitions_disjoint, engine_kfold, sample_cut_rows  # noqa: E402

REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894")  # validated categorical slots 1-3, fixed order


def parse_cap(text: str) -> int | None:
    """'none' -> None (uncapped target); otherwise a positive integer cap."""
    if text.lower() == "none":
        return None
    cap = int(text)
    if cap <= 0:
        raise argparse.ArgumentTypeError("cap must be positive or 'none'")
    return cap


def load_labelled_train(raw_dir: Path, subset: str) -> pd.DataFrame:
    """Training trajectories with uncapped RUL. Deliberately does not touch any test file."""
    return add_train_rul(load_trajectories(raw_dir / f"train_{subset}.txt"))


def cut_positions(va: pd.DataFrame, n_cuts: int, cut_seeds) -> np.ndarray:
    """Concatenated cut-row positions for every cut seed (va must have a 0..n-1 index)."""
    return np.concatenate([sample_cut_rows(va, n_cuts, s) for s in cut_seeds])


def run_fold(k: int, labelled: pd.DataFrame, train_ids, val_ids, candidates, args):
    """Fit and score every candidate in one fold. Returns (fold rows, pooled truncated rows)."""
    frame, cfg = build_fold_features(labelled, train_ids, val_ids)
    check_partitions_disjoint(frame)
    feats = feature_columns(frame)
    tr = frame[frame["partition"] == "train"]
    va = frame[frame["partition"] == "val"].reset_index(drop=True)
    y_val = va["rul"].to_numpy(dtype=float)
    pos = cut_positions(va, args.n_cuts, args.cut_seeds)
    print(f"fold {k}: {len(train_ids)} train / {len(val_ids)} val engines, {len(cfg.sensors)} sensors, "
          f"{len(feats)} features, {len(va)} val rows, {len(pos)} cut rows", flush=True)
    rows, pooled = [], []
    for model_name, cap in candidates:
        cand = f"{model_name}_{cap_label(cap)}"
        model, pred, fit_s, _ = fit_predict(model_name, args.seed, tr[feats],
                                            cap_target(tr["rul"], cap), va[feats])
        trunc, full = evaluate(y_val[pos], pred[pos]), evaluate(y_val, pred)
        rows.append({"candidate": cand, "model": model_name, "cap": cap_label(cap), "fold": k,
                     "trunc_rmse": trunc["rmse"], "trunc_mae": trunc["mae"],
                     "trunc_nasa": trunc["nasa_mean"], "trunc_n": trunc["n"],
                     "all_rmse": full["rmse"], "all_n": full["n"],
                     "train_time_s": fit_s, "model_size_mb": pickled_size_mb(model),
                     "n_sensors": len(cfg.sensors)})
        pooled.append(pd.DataFrame({"candidate": cand, "fold": k, "y": y_val[pos], "pred": pred[pos]}))
        print(f"  {cand:<20} trunc_rmse={trunc['rmse']:.4f} trunc_nasa={trunc['nasa_mean']:.3f} "
              f"all_rmse={full['rmse']:.4f} fit={fit_s:.2f}s", flush=True)
    return rows, pooled


def band_table(pooled: pd.DataFrame) -> pd.DataFrame:
    """Truncated RMSE and mean signed error per candidate and true-RUL band, pooled over folds."""
    rows = [{"candidate": c, **b} for c, g in pooled.groupby("candidate", sort=False)
            for b in band_metrics(g["y"], g["pred"])]
    return pd.DataFrame(rows)


def _fmt(v, nd: int) -> str:
    return f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)


def _md_table(df: pd.DataFrame, cols) -> list[str]:
    lines = ["| " + " | ".join(h for _, h, _ in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c], nd) for c, _, nd in cols) + " |")
    return lines


def write_markdown(summary: pd.DataFrame, bands: pd.DataFrame, choice: dict, info: dict, path: Path) -> None:
    """Report: rule first, then the CV table, the band table and the selection outcome."""
    cols = [("candidate", "candidate", 0), ("trunc_rmse_mean", "trunc RMSE mean", 2),
            ("trunc_rmse_std", "trunc RMSE std", 2), ("trunc_mae_mean", "trunc MAE mean", 2),
            ("trunc_mae_std", "trunc MAE std", 2), ("trunc_nasa_mean", "trunc NASA mean", 2),
            ("trunc_nasa_std", "trunc NASA std", 2), ("all_rmse_mean", "all RMSE mean", 2),
            ("all_rmse_std", "all RMSE std", 2), ("train_time_s_mean", "fit s (mean)", 2),
            ("model_size_mb_mean", "size MB (mean)", 2), ("contender", "contender", 0)]
    s = summary.assign(contender=summary["candidate"].isin(choice["contenders"]).map({True: "yes", False: ""}))
    wide = pd.DataFrame({"candidate": summary["candidate"]})
    n_by_band = bands.drop_duplicates("band").set_index("band")["n"]
    band_cols = [("candidate", "candidate", 0)]
    for b, _, _ in RUL_BANDS:
        sub = bands[bands["band"] == b].set_index("candidate")
        wide[f"rmse {b}"] = wide["candidate"].map(sub["rmse"])
        wide[f"mse {b}"] = wide["candidate"].map(sub["mean_signed_error"])
        band_cols += [(f"rmse {b}", f"{b} RMSE (n={n_by_band[b]})", 2),
                      (f"mse {b}", f"{b} mean signed err", 2)]
    lines = [
        f"# {info['subset']} cross-validated model selection", "",
        f"Generated {info['generated_at']} by `scripts/cv_select.py`. Runtime {info['runtime_s']:.0f} s.",
        f"{info['n_engines']} training engines, {info['n_splits']} engine-grouped folds (shuffle seed "
        f"{info['seed']}), model seed {info['seed']}. Truncated view: {info['n_cuts']} cut rows per validation "
        f"engine for each cut seed {info['cut_seeds']}. Sensors re-selected on each fold's training engines.",
        "The test set was not used.", "",
        "## Selection rule (fixed before results)", "", "```", SELECTION_RULE, "```", "",
        "## Cross-validation results (mean and sample std over folds)", "",
        "All scores are against the true, uncapped RUL; predictions clipped at >= 0. `cap` is the "
        "training-target cap only. trunc NASA = mean per-row NASA score (lower is better). "
        "Sorted by mean truncated RMSE. Values rounded for display; full precision in "
        f"`{info['subset']}_cv_results.csv` and `{info['subset']}_cv_folds.csv`.", "",
        *_md_table(s, cols), "",
        "## Truncated rows by true-RUL band (pooled over folds)", "",
        "Mean signed error = mean(pred - true); positive means late (over-estimated RUL).", "",
        *_md_table(wide, band_cols), "",
        "## Selected", "",
        f"- Best by mean truncated RMSE: **{choice['best_by_rmse']}**; 1 SE = {choice['best_rmse_se']:.3f}, "
        f"so the contender threshold is {choice['rmse_threshold']:.3f}.",
        f"- Contenders: {', '.join(choice['contenders'])}.",
        f"- Lowest mean truncated NASA among contenders (with ties within 1%): {', '.join(choice['nasa_tied'])}.",
        f"- **Selected: {choice['selected']}** -> `{info['artifact']}` (refitted on all "
        f"{info['n_engines']} engines).", "",
        f"![signed error by band](figures/{info['subset']}_cv_band_error.png)", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_band_error(bands: pd.DataFrame, top: list[str], title: str, path: Path) -> None:
    """Grouped bars: pooled mean signed error per RUL band for the given candidates (fixed colours)."""
    labels = [b for b, _, _ in RUL_BANDS]
    x, width = np.arange(len(labels)), 0.8 / len(top)
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for i, (cand, color) in enumerate(zip(top, SERIES)):
        vals = bands[bands["candidate"] == cand].set_index("band").reindex(labels)["mean_signed_error"]
        xs = x + (i - (len(top) - 1) / 2) * width
        bars = ax.bar(xs, vals, width * 0.92, color=color, label=cand, edgecolor="white", linewidth=1)
        ax.bar_label(bars, labels=[f"{v:+.1f}" for v in vals], padding=2, fontsize=8, color=INK)
    ax.axhline(0, color=INK_2, linewidth=1)
    n = bands.drop_duplicates("band").set_index("band").reindex(labels)["n"]
    ax.set_xticks(x, [f"true RUL {b}\n(n={n[b]} rows)" for b in labels])
    ax.set_ylabel("mean signed error, pred - true (cycles)\n> 0 = late", color=INK_2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.margins(y=0.15)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    ap.add_argument("--caps", nargs="+", type=parse_cap, default=[None, 125])
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cut-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-cuts", type=int, default=5)
    args = ap.parse_args()
    t_start = time.perf_counter()

    labelled = load_labelled_train(Path(args.raw_dir), args.subset)
    folds = engine_kfold(labelled["unit_id"], args.n_splits, args.seed)
    candidates = [(m, c) for m in args.models for c in args.caps]
    fold_rows, pooled = [], []
    for k, (train_ids, val_ids) in enumerate(folds):
        rows, pool = run_fold(k, labelled, train_ids, val_ids, candidates, args)
        fold_rows += rows
        pooled += pool

    per_fold = pd.DataFrame(fold_rows)
    summary = summarize_folds(per_fold)
    choice = select_candidate(summary)
    bands = band_table(pd.concat(pooled, ignore_index=True))

    cv_meta = cv_metadata(summary, folds, choice, choice["selected"], args.n_splits, args.seed,
                          args.cut_seeds, args.n_cuts)
    cap = None if choice["cap"] == "none" else int(choice["cap"])
    art_dir = refit_and_save(labelled, choice["model"], cap, args.seed, args.subset,
                             ARTIFACTS / f"{args.subset}_{choice['selected']}_cv", cv_meta, overwrite=True)

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    summary.to_csv(REPORTS / f"{args.subset}_cv_results.csv", index=False)
    per_fold.to_csv(REPORTS / f"{args.subset}_cv_folds.csv", index=False)
    bands.to_csv(REPORTS / f"{args.subset}_cv_bands.csv", index=False)
    top = summary["candidate"].head(3).tolist()
    plot_band_error(bands, top, f"{args.subset} CV: signed error by true-RUL band (top 3 by trunc RMSE)",
                    REPORTS / "figures" / f"{args.subset}_cv_band_error.png")
    runtime = time.perf_counter() - t_start
    info = {"subset": args.subset, "seed": args.seed, "n_splits": args.n_splits,
            "cut_seeds": args.cut_seeds, "n_cuts": args.n_cuts, "n_engines": labelled["unit_id"].nunique(),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runtime_s": runtime, "artifact": art_dir.relative_to(ROOT).as_posix()}
    write_markdown(summary, bands, choice, info, REPORTS / f"{args.subset}_cv_results.md")

    print("\n" + summary[["candidate", "trunc_rmse_mean", "trunc_rmse_std", "trunc_nasa_mean",
                          "all_rmse_mean", "train_time_s_mean"]].to_string(index=False))
    print(f"\nbest by RMSE: {choice['best_by_rmse']} (threshold {choice['rmse_threshold']:.4f})")
    print(f"contenders: {choice['contenders']}; NASA-tied: {choice['nasa_tied']}")
    print(f"selected: {choice['selected']} -> {art_dir.relative_to(ROOT).as_posix()}")
    print(f"total runtime: {runtime:.1f} s")


if __name__ == "__main__":
    main()
