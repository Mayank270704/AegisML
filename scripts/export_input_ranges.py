"""Write input_ranges.json (per-column min/max over the training engines) into a serving bundle.

The API uses it to warn when a request value lies outside what the model saw in training.
Ranges are computed on the raw training trajectories of the engines listed in the bundle's
metadata (split.train_engines), for cycle, setting_1..3 and sensor_1..21.

Usage:  python scripts/export_input_ranges.py [--artifact artifacts/FD001_lightgbm_none_cv] [--data-dir data/raw]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegisml.bundle import load_bundle  # noqa: E402
from aegisml.data.load import load_trajectories  # noqa: E402
from aegisml.serving.inference import INPUT_RANGES_FILE, RANGE_COLUMNS  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default=str(ROOT / "artifacts" / "FD001_lightgbm_none_cv"))
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    args = ap.parse_args(argv)

    art = Path(args.artifact)
    _, meta = load_bundle(art)
    subset = meta["subset"]
    train_file = Path(args.data_dir) / f"train_{subset}.txt"
    train = load_trajectories(train_file)
    engines = sorted(meta["split"]["train_engines"])
    if sorted(train["unit_id"].unique().tolist()) != engines:
        raise SystemExit(f"{train_file.name}: engines do not match the bundle's train_engines")
    part = train[train["unit_id"].isin(engines)]

    out = {
        "subset": subset,
        "source": train_file.name,
        "n_engines": len(engines),
        "n_rows": int(len(part)),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "created_by": "scripts/export_input_ranges.py",
        "columns": {c: {"min": float(part[c].min()), "max": float(part[c].max())} for c in RANGE_COLUMNS},
    }
    path = art / INPUT_RANGES_FILE
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path} ({len(engines)} engines, {len(part)} rows, {len(RANGE_COLUMNS)} columns)")
    for c, r in out["columns"].items():
        print(f"  {c:<10} min={r['min']:<12g} max={r['max']:g}")


if __name__ == "__main__":
    main()
