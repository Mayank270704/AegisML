"""Versioned model bundles: <dir>/model.joblib + <dir>/metadata.json.

`refit_and_save` is the single code path used to refit a cross-validated candidate on all
training engines (scripts/cv_select.py and scripts/refit_candidate.py both call it).
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import build_fold_features, feature_columns
from .models import MODEL_NAMES, cap_label, cap_target, fit_predict


def versions() -> dict[str, str]:
    """Library versions recorded in every bundle."""
    import lightgbm
    import sklearn

    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "joblib": joblib.__version__}


def parse_candidate(name: str) -> tuple[str, int | None]:
    """'<model>_<cap>' -> (model, cap); e.g. 'random_forest_none' -> ('random_forest', None)."""
    model, _, cap = name.rpartition("_")
    if model not in MODEL_NAMES:
        raise ValueError(f"unknown model in candidate {name!r}; models: {MODEL_NAMES}")
    if cap == "none":
        return model, None
    if not cap.isdigit() or int(cap) <= 0:
        raise ValueError(f"cap in candidate {name!r} must be 'none' or a positive integer")
    return model, int(cap)


def candidate_name(meta: dict) -> str:
    """Candidate label of a bundle, '<model>_<cap>', from its metadata."""
    return f"{meta['model']}_{cap_label(meta['cap'])}"


def cv_metadata(summary: pd.DataFrame, folds, choice: dict, candidate: str,
                n_splits: int, fold_seed: int, cut_seeds, n_cuts: int) -> dict:
    """The 'cv' and 'selection' blocks stored in a bundle refitted after cross-validation."""
    row = lambda c: summary[summary["candidate"] == c].iloc[0].to_dict()  # noqa: E731
    return {
        "cv": {"n_splits": n_splits, "fold_seed": fold_seed, "cut_seeds": list(cut_seeds),
               "n_cuts": n_cuts,
               "folds": [{"fold": k, "val_engines": np.asarray(v).tolist()} for k, (_, v) in enumerate(folds)],
               "summary": summary.to_dict(orient="records"),
               "selected_row": row(choice["selected"]),
               "candidate_row": row(candidate)},
        "selection": choice,
        "candidate": candidate,
        "selected_by_rule": candidate == choice["selected"],
    }


def _to_json(meta: dict) -> str:
    # numpy scalars (e.g. int64 counts from pandas) -> native Python for JSON.
    return json.dumps(meta, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def save_bundle(model, out_dir: Path, meta: dict, overwrite: bool = False) -> Path:
    """Write model.joblib and metadata.json. Refuses to replace an existing bundle unless overwrite."""
    out_dir = Path(out_dir)
    if (out_dir / "model.joblib").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a model; refusing to overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")
    (out_dir / "metadata.json").write_text(_to_json(meta), encoding="utf-8")
    return out_dir


def load_bundle(art_dir: Path) -> tuple[object, dict]:
    """Return (model, metadata) from a bundle directory."""
    art_dir = Path(art_dir)
    meta = json.loads((art_dir / "metadata.json").read_text(encoding="utf-8"))
    return joblib.load(art_dir / "model.joblib"), meta


def refit_and_save(labelled: pd.DataFrame, model_name: str, cap: int | None, seed: int, subset: str,
                   out_dir: Path, meta_extra: dict, overwrite: bool = False) -> Path:
    """Refit one candidate on all engines (sensor selection on all engines) and save the bundle."""
    ids = np.unique(labelled["unit_id"])
    frame, cfg = build_fold_features(labelled, ids, [])
    feats = feature_columns(frame)
    model, _, fit_s, _ = fit_predict(model_name, seed, frame[feats],
                                     cap_target(frame["rul"], cap), frame[feats].iloc[:1])
    meta = {
        "subset": subset, "model": model_name, "cap": cap, "seed": seed,
        "features": feats, "feature_config": cfg.to_dict(),
        "split": {"scheme": "refit on all training engines after CV", "train_engines": ids.tolist()},
        "trained_on": {"engines": len(ids), "rows": len(frame), "fit_time_s": fit_s},
        "versions": versions(),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **meta_extra,
    }
    return save_bundle(model, out_dir, meta, overwrite)
