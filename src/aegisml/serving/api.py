"""FastAPI inference service for the AegisML serving bundle. Contract: docs/api.md.

Run:  uvicorn aegisml.serving.api:app --app-dir src --port 8000

Configuration (read once at startup):
  AEGISML_ARTIFACT  bundle folder (default artifacts/FD001_lightgbm_none_cv)
  AEGISML_DATA_DIR  raw C-MAPSS folder holding test_<subset>.txt and RUL_<subset>.txt for the
                    demo engines (default data/raw)
"""
from __future__ import annotations

import logging
import math
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AllowInfNan, BaseModel, ConfigDict, Field, Strict, StrictInt, field_validator

from .. import __version__
from ..bundle import candidate_name
from ..data.load import load_test_rul, load_trajectories
from .inference import INPUT_COLUMNS, Bundle, InputError, load_bundle, predict_all_cycles, predict_history

DEFAULT_ARTIFACT = "artifacts/FD001_lightgbm_none_cv"
DEFAULT_DATA_DIR = "data/raw"
MAX_HISTORY_ROWS = 1000
DISCLAIMER = "Research prototype on simulated C-MAPSS data. Not for maintenance decisions."

logger = logging.getLogger("aegisml.serving")

# Finite float: ints are accepted (e.g. 100 from a JS client), bools, strings, NaN and inf are not.
FiniteFloat = Annotated[float, Strict(), AllowInfNan(False)]


# ---------------------------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------------------------
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CycleRow(_Strict):
    """One engine cycle: operating settings and the 21 raw sensors (C-MAPSS column names)."""
    cycle: StrictInt = Field(ge=1)
    setting_1: FiniteFloat
    setting_2: FiniteFloat
    setting_3: FiniteFloat
    sensor_1: FiniteFloat
    sensor_2: FiniteFloat
    sensor_3: FiniteFloat
    sensor_4: FiniteFloat
    sensor_5: FiniteFloat
    sensor_6: FiniteFloat
    sensor_7: FiniteFloat
    sensor_8: FiniteFloat
    sensor_9: FiniteFloat
    sensor_10: FiniteFloat
    sensor_11: FiniteFloat
    sensor_12: FiniteFloat
    sensor_13: FiniteFloat
    sensor_14: FiniteFloat
    sensor_15: FiniteFloat
    sensor_16: FiniteFloat
    sensor_17: FiniteFloat
    sensor_18: FiniteFloat
    sensor_19: FiniteFloat
    sensor_20: FiniteFloat
    sensor_21: FiniteFloat


assert list(CycleRow.model_fields) == INPUT_COLUMNS


class PredictRequest(_Strict):
    history: list[CycleRow] = Field(min_length=1, max_length=MAX_HISTORY_ROWS,
                                    description="Cycle history of one engine, any order")

    @field_validator("history")
    @classmethod
    def _unique_cycles(cls, rows: list[CycleRow]) -> list[CycleRow]:
        seen, dup = set(), set()
        for r in rows:
            (dup if r.cycle in seen else seen).add(r.cycle)
        if dup:
            raise ValueError(f"duplicate cycles: {sorted(dup)[:10]}")
        return rows


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str
    model_name: str
    cap: int | None
    trained_at: str | None
    feature_version: str
    n_features: int
    sensors: list[str]
    validation_metrics: dict[str, Any] | None
    serving_note: str


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    predicted_rul: float
    model_id: str
    cycles_used: int
    last_cycle: int
    warnings: list[str]
    disclaimer: str = DISCLAIMER


class EngineSummary(BaseModel):
    unit_id: int
    n_cycles: int
    last_cycle: int


class EngineHistory(BaseModel):
    unit_id: int
    rows: list[CycleRow]


class PredictionPoint(BaseModel):
    cycle: int
    predicted_rul: float


class EnginePredictions(BaseModel):
    unit_id: int
    points: list[PredictionPoint]
    benchmark_terminal_rul: int | None
    disclaimer: str = DISCLAIMER


# ---------------------------------------------------------------------------------------------
# Startup state
# ---------------------------------------------------------------------------------------------
def _validation_metrics(meta: dict) -> dict[str, Any] | None:
    """Cross-validation summary row of this candidate, if the bundle stores one."""
    row = meta.get("cv", {}).get("candidate_row")
    if not row:
        return None
    keep = {k: v for k, v in row.items() if k.startswith(("trunc_", "all_")) or k == "n_folds"}
    cv = meta["cv"]
    return {"source": f"{cv.get('n_splits')}-fold engine-grouped CV on the {meta.get('subset')} "
                      f"training engines; trunc_* = truncated cut rows, all_* = all rows of "
                      f"validation engines; scored against true uncapped RUL",
            **keep}


def _serving_note(meta: dict) -> str:
    name = candidate_name(meta)
    sel = meta.get("selection", {}).get("selected")
    if sel and meta.get("selected_by_rule") is False:
        how = (f"{name} was chosen post-hoc as the serving model from the cross-validation RUL-band "
               f"table; the pre-registered selection rule picked {sel} (see docs/decisions.md).")
    elif sel:
        how = f"{name} was picked by the pre-registered selection rule."
    else:
        how = f"{name}; no selection record in the bundle."
    return f"{how} {DISCLAIMER}"


def _load_demo(data_dir: Path, subset: str) -> tuple[dict[int, pd.DataFrame], dict[int, int]]:
    """Demo engines = the subset's test trajectories (and terminal RUL labels, demo only)."""
    traj_file, rul_file = data_dir / f"test_{subset}.txt", data_dir / f"RUL_{subset}.txt"
    if not traj_file.exists():
        logger.warning("demo data not found at %s; /engines will be empty", traj_file)
        return {}, {}
    test = load_trajectories(traj_file)
    engines = {int(u): g[INPUT_COLUMNS].reset_index(drop=True) for u, g in test.groupby("unit_id")}
    rul: dict[int, int] = {}
    if rul_file.exists():
        labels = load_test_rul(rul_file)
        if len(labels) == len(engines):
            rul = {int(u): int(v) for u, v in labels.items()}
        else:
            logger.warning("%s has %d rows for %d engines; benchmark RUL disabled",
                           rul_file.name, len(labels), len(engines))
    return engines, rul


def _configure_logging() -> None:
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logger.propagate = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_logging()
    art = Path(os.environ.get("AEGISML_ARTIFACT", DEFAULT_ARTIFACT))
    data_dir = Path(os.environ.get("AEGISML_DATA_DIR", DEFAULT_DATA_DIR))
    t0 = time.perf_counter()
    bundle = load_bundle(art)
    if bundle.input_ranges is None:
        logger.warning("%s has no input_ranges.json; out-of-range warnings are disabled "
                       "(run scripts/export_input_ranges.py)", bundle.path)
    engines, rul = _load_demo(data_dir, bundle.meta["subset"])
    app.state.bundle, app.state.engines, app.state.rul = bundle, engines, rul
    app.state.pred_cache = {}
    logger.info("loaded %s (%d features) and %d demo engines from %s in %.0f ms",
                bundle.model_id, len(bundle.features), len(engines), data_dir,
                (time.perf_counter() - t0) * 1e3)
    yield
    app.state.pred_cache.clear()


app = FastAPI(title="AegisML RUL inference", version=__version__, lifespan=lifespan,
              description="Remaining-useful-life prediction for one engine from its cycle history. "
                          + DISCLAIMER)


@app.middleware("http")
async def log_latency(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    logger.info("%s %s -> %d in %.1f ms", request.method, request.url.path, response.status_code,
                (time.perf_counter() - t0) * 1e3)
    return response


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats (which JSON cannot encode) with their string form, recursively."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    # FastAPI's default handler echoes the rejected input; a NaN/inf input would make the 422
    # body itself unencodable and turn it into a 500.
    return JSONResponse(status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))})


@app.exception_handler(InputError)
async def _input_error(request: Request, exc: InputError):
    # Same shape as FastAPI's own 422 body.
    return JSONResponse(status_code=422, content={"detail": [
        {"type": "value_error", "loc": ["body", "history"], "msg": str(exc)}]})


def _bundle(request: Request) -> Bundle:
    return request.app.state.bundle


def _engine(request: Request, unit_id: int) -> pd.DataFrame:
    df = request.app.state.engines.get(unit_id)
    if df is None:
        raise HTTPException(status_code=404, detail=f"unknown unit_id {unit_id}")
    return df


# ---------------------------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    return HealthResponse(status="ok", version=__version__,
                          model_loaded=getattr(request.app.state, "bundle", None) is not None)


@app.get("/model/info", response_model=ModelInfo)
def model_info(request: Request):
    b = _bundle(request)
    return ModelInfo(model_id=b.model_id, model_name=b.meta["model"], cap=b.meta.get("cap"),
                     trained_at=b.meta.get("trained_at"), feature_version=b.cfg.version,
                     n_features=len(b.features), sensors=list(b.cfg.sensors),
                     validation_metrics=_validation_metrics(b.meta), serving_note=_serving_note(b.meta))


@app.post("/predict/rul", response_model=PredictResponse)
def predict_rul(body: PredictRequest, request: Request):
    b = _bundle(request)
    rows = pd.DataFrame([r.model_dump() for r in body.history], columns=INPUT_COLUMNS)
    p = predict_history(b, rows)
    return PredictResponse(predicted_rul=p.predicted_rul, model_id=b.model_id, cycles_used=p.cycles_used,
                           last_cycle=p.last_cycle, warnings=p.warnings)


@app.get("/engines", response_model=list[EngineSummary])
def engines(request: Request):
    return [EngineSummary(unit_id=u, n_cycles=len(df), last_cycle=int(df["cycle"].iloc[-1]))
            for u, df in sorted(request.app.state.engines.items())]


@app.get("/engines/{unit_id}/history", response_model=EngineHistory)
def engine_history(unit_id: int, request: Request):
    df = _engine(request, unit_id)
    rows = df.astype({"cycle": int}).to_dict(orient="records")
    return EngineHistory(unit_id=unit_id, rows=rows)


@app.get("/engines/{unit_id}/predictions", response_model=EnginePredictions)
def engine_predictions(unit_id: int, request: Request):
    df = _engine(request, unit_id)
    cache = request.app.state.pred_cache
    if unit_id not in cache:
        pred = predict_all_cycles(_bundle(request), df)
        cache[unit_id] = [PredictionPoint(cycle=int(c), predicted_rul=float(r))
                          for c, r in zip(pred["cycle"], pred["predicted_rul"])]
    return EnginePredictions(unit_id=unit_id, points=cache[unit_id],
                             benchmark_terminal_rul=request.app.state.rul.get(unit_id))
