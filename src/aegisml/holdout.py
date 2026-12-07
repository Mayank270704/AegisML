"""One-shot held-out (test-set) evaluation of several model bundles, and its reports.

Nothing here chooses or tunes a model: roles (headline / serving) are read from a file written
before the test set is used, and every run is appended to a log so repeated use is visible.
Plots use matplotlib's Figure API directly, so no pyplot backend state is needed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .bundle import candidate_name
from .features import feature_columns
from .metrics import RUL_BANDS, band_metrics, evaluate

ROLE_LABELS = {"headline": "headline (pre-registered rule)", "serving": "serving (post-hoc)"}
INK, INK_2, GRID, AXIS, SERIES_1 = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"


def load_roles(path: Path) -> dict[str, str]:
    """Map candidate -> role label from a roles file; {} if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return {}
    spec = json.loads(path.read_text(encoding="utf-8"))
    roles: dict[str, list[str]] = {}
    for role in ("headline", "serving"):
        if role in spec:
            roles.setdefault(spec[role]["candidate"], []).append(ROLE_LABELS[role])
    return {c: "; ".join(r) for c, r in roles.items()}


def check_inputs(bundles: list[tuple[Path, object, dict]], test: pd.DataFrame) -> str:
    """Validate bundles against the test frame before any prediction. Returns the subset name."""
    names = [candidate_name(m) for _, _, m in bundles]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate candidates: {names}")
    subsets = {m["subset"] for _, _, m in bundles}
    if len(subsets) != 1:
        raise ValueError(f"bundles are from different subsets: {sorted(subsets)}")
    if test["unit_id"].duplicated().any():
        raise ValueError("test features must have exactly one row per engine")
    got = feature_columns(test)
    for path, _, meta in bundles:
        if meta["features"] != got:
            missing = sorted(set(meta["features"]) - set(got))
            extra = sorted(set(got) - set(meta["features"]))
            raise ValueError(f"{path.name}: feature mismatch, missing={missing[:5]} extra={extra[:5]} "
                             f"(same set, different order: {not missing and not extra})")
    return subsets.pop()


def check_headline(bundles: list[tuple[Path, object, dict]], roles: dict[str, str]) -> None:
    """The headline candidate must be the one the stored selection rule picked, if recorded."""
    for path, _, meta in bundles:
        name = candidate_name(meta)
        if ROLE_LABELS["headline"] in roles.get(name, "") and "selection" in meta:
            if meta["selection"]["selected"] != name:
                raise ValueError(f"{path.name}: marked headline but the rule picked "
                                 f"{meta['selection']['selected']}")


def predict_frame(bundles: list[tuple[Path, object, dict]], test: pd.DataFrame) -> pd.DataFrame:
    """Long frame: candidate, unit_id, cycle, y_true, y_pred (clipped >= 0), error = pred - true."""
    parts = []
    for _, model, meta in bundles:
        pred = np.clip(model.predict(test[meta["features"]]), 0, None)
        parts.append(pd.DataFrame({
            "candidate": candidate_name(meta), "unit_id": test["unit_id"].to_numpy(),
            "cycle": test["cycle"].to_numpy(), "y_true": test["rul"].to_numpy(dtype=float),
            "y_pred": pred}))
    out = pd.concat(parts, ignore_index=True)
    out["error"] = out["y_pred"] - out["y_true"]
    return out


def results_table(preds: pd.DataFrame, artifacts: dict[str, str], roles: dict[str, str]) -> pd.DataFrame:
    """One row per candidate (input order): artifact, role and evaluate() metrics."""
    rows = []
    for cand, g in preds.groupby("candidate", sort=False):
        rows.append({"artifact": artifacts[cand], "candidate": cand, "role": roles.get(cand, ""),
                     **evaluate(g["y_true"], g["y_pred"])})
    return pd.DataFrame(rows)


def band_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Per candidate and true-RUL band: n, RMSE, mean signed error."""
    return pd.DataFrame([{"candidate": c, **b} for c, g in preds.groupby("candidate", sort=False)
                         for b in band_metrics(g["y_true"], g["y_pred"])])


def worst_engines(preds: pd.DataFrame, candidate: str, k: int = 10) -> pd.DataFrame:
    """The k engines with the largest absolute error for one candidate."""
    g = preds[preds["candidate"] == candidate].copy()
    g["abs_error"] = g["error"].abs()
    return g.sort_values(["abs_error", "unit_id"], ascending=[False, True]).head(k).reset_index(drop=True)


def read_runs(log_path: Path) -> list[dict]:
    log_path = Path(log_path)
    return json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []


def append_run(log_path: Path, runs: list[dict], entry: dict) -> None:
    """Append one run entry to the JSON log (a list of entries)."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps([*runs, entry], indent=2), encoding="utf-8")


def plot_scatter(y: np.ndarray, pred: np.ndarray, title: str, path: Path) -> None:
    """Predicted vs true RUL, one point per test engine, with the identity line."""
    fig = Figure(figsize=(5.6, 5.4), dpi=150)
    ax = fig.add_subplot()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    hi = float(max(np.max(y), np.max(pred))) * 1.05
    ax.plot([0, hi], [0, hi], color=INK_2, linewidth=1, linestyle="--", label="perfect prediction")
    ax.scatter(y, pred, s=30, color=SERIES_1, edgecolors="white", linewidths=1.0, label="test engine")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("true RUL (cycles)", color=INK_2)
    ax.set_ylabel("predicted RUL (cycles)", color=INK_2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)


def _fmt(v, nd: int) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:+.{nd}f}" if nd < 0 else f"{v:.{nd}f}"
    return str(v)


def _md_table(df: pd.DataFrame, cols) -> list[str]:
    lines = ["| " + " | ".join(h for _, h, _ in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c], nd) for c, _, nd in cols) + " |")
    return lines


def _band_wide(bands: pd.DataFrame, order: list[str]) -> tuple[pd.DataFrame, list]:
    wide = pd.DataFrame({"candidate": order})
    cols = [("candidate", "candidate", 0)]
    n_by_band = bands.drop_duplicates("band").set_index("band")["n"]
    for b, _, _ in RUL_BANDS:
        sub = bands[bands["band"] == b].set_index("candidate")
        wide[f"rmse {b}"] = wide["candidate"].map(sub["rmse"])
        wide[f"mse {b}"] = wide["candidate"].map(sub["mean_signed_error"])
        cols += [(f"rmse {b}", f"{b} RMSE (n={n_by_band[b]})", 2), (f"mse {b}", f"{b} mean signed err", 2)]
    return wide, cols


def write_markdown(results: pd.DataFrame, bands: pd.DataFrame, worst: pd.DataFrame | None,
                   serving: str | None, info: dict, path: Path) -> None:
    """Test report: metrics per artifact (roles marked), band table, worst engines of the serving model."""
    cols = [("candidate", "candidate", 0), ("role", "role", 0), ("artifact", "artifact", 0),
            ("n", "n", 0), ("mae", "MAE", 2), ("rmse", "RMSE", 2), ("r2", "R2", 3),
            ("nasa_sum", "NASA sum", 1), ("nasa_mean", "NASA mean", 2)]
    wide, band_cols = _band_wide(bands, results["candidate"].tolist())
    lines = [
        f"# {info['subset']} test-set results", "",
        f"Generated {info['timestamp']} by `scripts/final_test_eval.py`. Test-set run number "
        f"{info['run_number']} in `{info['log']}`.",
        f"Test rows: last observed cycle of each of {info['n_engines']} test engines, scored against the "
        "provided terminal RUL. Predictions clipped at >= 0. NASA score: lower is better.",
        f"Roles were fixed before this run in `{info['roles_file']}` (see `docs/decisions.md`).",
        "Values rounded for display; full precision in the CSV files.", "",
        "## Metrics per model", "", *_md_table(results, cols), "",
        "## By true-RUL band", "",
        "Mean signed error = mean(pred - true); positive means late (over-estimated RUL).", "",
        *_md_table(wide, band_cols), "",
    ]
    if worst is not None:
        wcols = [("unit_id", "unit_id", 0), ("cycle", "last observed cycle", 0), ("y_true", "true RUL", 0),
                 ("y_pred", "predicted RUL", 2), ("error", "pred - true", 2)]
        lines += [f"## 10 worst test engines by absolute error: {serving} (serving model)", "",
                  *_md_table(worst.assign(y_true=worst["y_true"].astype(int)), wcols), ""]
    lines += ["## Figures", ""]
    lines += [f"![{c}](figures/{info['subset']}_test_scatter_{c}.png)" for c in results["candidate"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
