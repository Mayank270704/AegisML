"""Train baseline and tree models on training engines, compare them on validation engines.

Reads only <subset>_trainval_features.csv; the test CSV is never opened here.
Every score is computed against the TRUE (uncapped) RUL, after clipping predictions at >= 0.
Two validation views:
  all       - every row of every validation engine
  truncated - n_cuts random rows per validation engine (seeded), mimicking how test engines
              are cut off before failure. This is the view used to choose the model.
The best (model, cap) by truncated RMSE is refitted on the train partition only and saved as
artifacts/<subset>_<model>_<cap>/{model.joblib, metadata.json}.

Usage:  python scripts/train_eval.py --subset FD001 [--caps none 125]
        [--models mean ridge random_forest lightgbm] [--seed 42] [--n-cuts 5]
Outputs: reports/<subset>_val_results.{csv,md}, reports/figures/<subset>_val_{scatter,residuals}.png
"""
from __future__ import annotations

import argparse
import json
import pickle
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegisml.features import feature_columns  # noqa: E402
from aegisml.metrics import evaluate  # noqa: E402
from aegisml.models import MODEL_NAMES, make_model  # noqa: E402
from aegisml.splits import check_partitions_disjoint, sample_cut_rows  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
METRIC_KEYS = ("rmse", "mae", "r2", "nasa_sum", "nasa_mean", "n")

# Chart colours (validated categorical slot 1 + neutral chrome).
INK, INK_2, GRID, CONTEXT, HIGHLIGHT = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"


def parse_cap(text: str) -> int | None:
    """'none' -> None (uncapped target); otherwise a positive integer cap."""
    if text.lower() == "none":
        return None
    cap = int(text)
    if cap <= 0:
        raise argparse.ArgumentTypeError("cap must be positive or 'none'")
    return cap


def cap_label(cap: int | None) -> str:
    return "none" if cap is None else str(cap)


def train_target(y: pd.Series, cap: int | None) -> pd.Series:
    """Training target: true RUL, optionally clipped from above at `cap`."""
    return y if cap is None else y.clip(upper=cap)


def pickled_size_mb(model) -> float:
    """Size of the pickled estimator in MB (10**6 bytes)."""
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / 1e6


def fit_and_predict(name: str, seed: int, X_tr, y_tr, X_val) -> tuple[object, np.ndarray, float, float]:
    """Fit a fresh model, predict validation rows clipped at >= 0. Returns (model, pred, fit_s, predict_s)."""
    model = make_model(name, seed)
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = np.clip(model.predict(X_val), 0, None)
    predict_s = time.perf_counter() - t0
    return model, pred, fit_s, predict_s


def score_views(y_val: np.ndarray, pred: np.ndarray, cut_pos: np.ndarray) -> dict[str, float | int]:
    """Metrics on all validation rows ('all_*') and on the truncated cut rows ('trunc_*')."""
    out = {f"all_{k}": v for k, v in evaluate(y_val, pred).items()}
    out.update({f"trunc_{k}": v for k, v in evaluate(y_val[cut_pos], pred[cut_pos]).items()})
    return out


def run_grid(df: pd.DataFrame, feats: list[str], caps, models, seed: int, cut_pos: np.ndarray):
    """Fit every (cap, model) on train rows, score on val rows. Returns (results frame, predictions)."""
    tr, va = df[df["partition"] == "train"], df[df["partition"] == "val"]
    y_val = va["rul"].to_numpy(dtype=float)  # true, uncapped
    rows, preds = [], {}
    for cap in caps:
        y_tr = train_target(tr["rul"], cap)
        for name in models:
            model, pred, fit_s, predict_s = fit_and_predict(name, seed, tr[feats], y_tr, va[feats])
            row = {"model": name, "cap": cap_label(cap), **score_views(y_val, pred, cut_pos),
                   "train_time_s": fit_s, "predict_time_s": predict_s,
                   "model_size_mb": pickled_size_mb(model)}
            rows.append(row)
            preds[(name, cap_label(cap))] = pred
            print(f"  {name:<14} cap={cap_label(cap):<5} trunc_rmse={row['trunc_rmse']:.4f} "
                  f"all_rmse={row['all_rmse']:.4f} fit={fit_s:.2f}s")
    res = pd.DataFrame(rows).sort_values("trunc_rmse", kind="stable").reset_index(drop=True)
    return res, preds


def _fmt(v, nd: int) -> str:
    return f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)


def write_markdown(res: pd.DataFrame, path: Path, info: dict) -> None:
    """Results table sorted by truncated RMSE. Display values are rounded; the CSV has full precision."""
    cols = [("model", 0), ("cap", 0), ("trunc_rmse", 2), ("trunc_mae", 2), ("trunc_r2", 3),
            ("trunc_nasa_sum", 1), ("trunc_nasa_mean", 2), ("all_rmse", 2), ("all_mae", 2),
            ("all_r2", 3), ("all_nasa_mean", 2), ("train_time_s", 2), ("predict_time_s", 3),
            ("model_size_mb", 2)]
    lines = [
        f"# {info['subset']} validation results",
        "",
        f"Generated {info['generated_at']} by `scripts/train_eval.py` (seed {info['seed']}).",
        f"Train: {info['train_engines']} engines / {info['train_rows']} rows. "
        f"Validation: {info['val_engines']} engines / {info['val_rows']} rows "
        f"(truncated view: {info['trunc_rows']} rows, {info['n_cuts']} seeded random cuts per engine).",
        "",
        "All scores use the true, uncapped RUL; predictions are clipped at >= 0. `cap` is the",
        "training-target cap only. Sorted by truncated RMSE (the model-selection metric).",
        "Values are rounded for display; full precision is in the CSV. NASA score: lower is better.",
        "",
        "| " + " | ".join(c for c, _ in cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for _, r in res.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c], nd) for c, nd in cols) + " |")
    best = res.iloc[0]
    lines += ["", f"Selected: **{best['model']}**, cap **{best['cap']}** "
              f"(lowest truncated RMSE). Saved to `{info['artifact']}`.", "",
              f"![pred vs true](figures/{info['subset']}_val_scatter.png)",
              f"![residuals](figures/{info['subset']}_val_residuals.png)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(CONTEXT)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_scatter(y: np.ndarray, pred: np.ndarray, cut_pos: np.ndarray, title: str, path: Path) -> None:
    """Predicted vs true RUL: all validation rows in grey, truncated cut rows highlighted."""
    fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=150)
    _style(ax)
    ax.scatter(y, pred, s=6, color=CONTEXT, alpha=0.6, linewidths=0, label="all validation rows")
    ax.scatter(y[cut_pos], pred[cut_pos], s=30, color=HIGHLIGHT, edgecolors="white",
               linewidths=1.0, label="truncated cut rows")
    hi = float(max(y.max(), pred.max())) * 1.03
    ax.plot([0, hi], [0, hi], color=INK_2, linewidth=1, linestyle="--", label="perfect prediction")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("true RUL (cycles)", color=INK_2)
    ax.set_ylabel("predicted RUL (cycles)", color=INK_2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_residuals(y: np.ndarray, pred: np.ndarray, cut_pos: np.ndarray, title: str, path: Path) -> None:
    """Histogram of pred - true (density, so the two views share a scale). > 0 means late."""
    resid = pred - y
    bins = np.histogram_bin_edges(resid, bins=50)
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=150)
    _style(ax)
    ax.hist(resid, bins=bins, density=True, color=CONTEXT, label="all validation rows")
    ax.hist(resid[cut_pos], bins=bins, density=True, histtype="step", linewidth=2,
            color=HIGHLIGHT, label="truncated cut rows")
    ax.axvline(0, color=INK_2, linewidth=1, linestyle="--")
    ax.set_xlabel("pred - true RUL (cycles); > 0 = late prediction", color=INK_2)
    ax.set_ylabel("density", color=INK_2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def versions() -> dict[str, str]:
    import lightgbm
    import sklearn

    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "joblib": joblib.__version__}


def save_bundle(model, out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--caps", nargs="+", type=parse_cap, default=[None, 125])
    ap.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-cuts", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(PROCESSED / f"{args.subset}_trainval_features.csv")
    train_ids, val_ids = check_partitions_disjoint(df)
    feats = feature_columns(df)
    va = df[df["partition"] == "val"].reset_index(drop=True)
    cut_pos = sample_cut_rows(va, args.n_cuts, args.seed)  # positions == labels after reset_index
    print(f"{args.subset}: {len(train_ids)} train / {len(val_ids)} val engines, {len(feats)} features, "
          f"{len(cut_pos)} truncated val rows")

    res, preds = run_grid(df, feats, args.caps, args.models, args.seed, cut_pos)
    best = res.iloc[0]
    best_cap = None if best["cap"] == "none" else int(best["cap"])
    art_dir = ARTIFACTS / f"{args.subset}_{best['model']}_{best['cap']}"

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    res.to_csv(REPORTS / f"{args.subset}_val_results.csv", index=False)
    info = {"subset": args.subset, "seed": args.seed, "n_cuts": args.n_cuts,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "train_engines": len(train_ids), "val_engines": len(val_ids),
            "train_rows": int((df["partition"] == "train").sum()), "val_rows": len(va),
            "trunc_rows": len(cut_pos), "artifact": art_dir.relative_to(ROOT).as_posix()}
    write_markdown(res, REPORTS / f"{args.subset}_val_results.md", info)

    y_val = va["rul"].to_numpy(dtype=float)
    title = f"{args.subset} validation - {best['model']}, cap {best['cap']}"
    best_pred = preds[(best["model"], best["cap"])]
    plot_scatter(y_val, best_pred, cut_pos, title, REPORTS / "figures" / f"{args.subset}_val_scatter.png")
    plot_residuals(y_val, best_pred, cut_pos, title, REPORTS / "figures" / f"{args.subset}_val_residuals.png")

    # Refit the chosen configuration on the train partition only and save it.
    tr = df[df["partition"] == "train"]
    model, pred, _, _ = fit_and_predict(best["model"], args.seed, tr[feats],
                                        train_target(tr["rul"], best_cap), va[feats])
    refit_diff = float(np.max(np.abs(pred - best_pred)))
    meta = {
        "subset": args.subset, "model": best["model"], "cap": best_cap, "seed": args.seed,
        "features": feats,
        "feature_config": json.loads((PROCESSED / f"{args.subset}_feature_config.json").read_text()),
        "split": json.loads((PROCESSED / f"{args.subset}_split.json").read_text()),
        "trained_on": {"partition": "train", "engines": len(train_ids), "rows": len(tr)},
        "versions": versions(),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection": {"metric": "trunc_rmse", "n_cuts": args.n_cuts, "cut_seed": args.seed},
        "validation_metrics": score_views(y_val, pred, cut_pos),
        "refit_max_abs_pred_diff_vs_comparison_run": refit_diff,
    }
    save_bundle(model, art_dir, meta)

    print("\n" + res[["model", "cap", "trunc_rmse", "trunc_mae", "trunc_r2", "trunc_nasa_mean",
                      "all_rmse", "train_time_s", "model_size_mb"]].to_string(index=False))
    print(f"\nbest: {best['model']} cap={best['cap']} -> {art_dir.relative_to(ROOT).as_posix()}")
    print(f"refit max |pred diff| vs comparison run: {refit_diff:.3g}")
    print(f"wrote {(REPORTS / f'{args.subset}_val_results.md').relative_to(ROOT).as_posix()} and figures")


if __name__ == "__main__":
    main()
