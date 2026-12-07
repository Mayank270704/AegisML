"""Small typed HTTP client for the AegisML API. No model code is imported here."""

from __future__ import annotations

import os
from typing import Any, Iterable, TypedDict

import requests

ENV_VAR = "AEGISML_API_URL"
DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_TIMEOUT = 10.0
START_HINT = "Start it with: uvicorn aegisml.serving.api:app --app-dir src --port 8000"


# --------------------------------------------------------------------- types
class Health(TypedDict):
    status: str
    version: str
    model_loaded: bool


class ModelInfo(TypedDict):
    model_id: str
    model_name: str
    cap: Any
    trained_at: str
    feature_version: Any
    n_features: int
    sensors: list[str]
    validation_metrics: dict[str, Any]
    serving_note: str


class EngineSummary(TypedDict):
    unit_id: int
    n_cycles: int
    last_cycle: int


class EngineHistory(TypedDict):
    unit_id: int
    rows: list[dict[str, float]]


class PredictionPoint(TypedDict):
    cycle: int
    predicted_rul: float


class EnginePredictions(TypedDict):
    unit_id: int
    points: list[PredictionPoint]
    benchmark_terminal_rul: int | None
    disclaimer: str


class RulPrediction(TypedDict):
    predicted_rul: float
    model_id: str
    cycles_used: int
    last_cycle: int
    warnings: list[str]
    disclaimer: str


# -------------------------------------------------------------------- errors
class ApiError(RuntimeError):
    """Base class for every error raised by this client."""


class ApiUnavailableError(ApiError):
    """The API could not be reached (connection refused, DNS failure, timeout)."""


class ApiResponseError(ApiError):
    """The API answered, but with a non-200 status or an unexpected body."""

    def __init__(self, message: str, status_code: int | None = None, detail: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


# ------------------------------------------------------------------- helpers
def base_url_from_env() -> str:
    return (os.environ.get(ENV_VAR) or DEFAULT_BASE_URL).rstrip("/")


def _require(payload: Any, keys: Iterable[str], where: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ApiResponseError(f"{where}: expected a JSON object, got {type(payload).__name__}")
    missing = [k for k in keys if k not in payload]
    if missing:
        raise ApiResponseError(f"{where}: response is missing keys {missing}")
    return payload


def _error_detail(resp: requests.Response) -> Any:
    try:
        body = resp.json()
    except ValueError:
        return (resp.text or "").strip()[:500] or None
    if isinstance(body, dict) and "detail" in body:
        return body["detail"]
    return body


# -------------------------------------------------------------------- client
class AegisClient:
    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        session: requests.Session | None = None,
    ):
        self.base_url = (base_url or base_url_from_env()).rstrip("/")
        self.timeout = timeout
        self._session = session or requests.Session()

    def _request(self, method: str, path: str, json: Any = None) -> Any:
        url = f"{self.base_url}{path}"
        where = f"{method} {path}"
        try:
            resp = self._session.request(method, url, json=json, timeout=self.timeout)
        except requests.Timeout as exc:
            raise ApiUnavailableError(
                f"AegisML API at {self.base_url} did not respond within {self.timeout:g}s ({where}). {START_HINT}"
            ) from exc
        except requests.ConnectionError as exc:
            raise ApiUnavailableError(
                f"Cannot reach the AegisML API at {self.base_url} ({where}). Is it running? {START_HINT}"
            ) from exc
        except requests.RequestException as exc:
            raise ApiError(f"Request to AegisML API failed ({where}): {exc}") from exc

        if resp.status_code != 200:
            detail = _error_detail(resp)
            msg = f"AegisML API returned HTTP {resp.status_code} for {where}"
            if detail:
                msg += f": {detail}"
            raise ApiResponseError(msg, status_code=resp.status_code, detail=detail)
        try:
            return resp.json()
        except ValueError as exc:
            raise ApiResponseError(f"{where}: response was not valid JSON", status_code=200) from exc

    # One method per endpoint ------------------------------------------------
    def health(self) -> Health:
        return _require(self._request("GET", "/health"), Health.__annotations__, "GET /health")  # type: ignore[return-value]

    def model_info(self) -> ModelInfo:
        return _require(self._request("GET", "/model/info"), ModelInfo.__annotations__, "GET /model/info")  # type: ignore[return-value]

    def engines(self) -> list[EngineSummary]:
        payload = self._request("GET", "/engines")
        if not isinstance(payload, list):
            raise ApiResponseError(f"GET /engines: expected a JSON list, got {type(payload).__name__}")
        return [_require(item, EngineSummary.__annotations__, "GET /engines") for item in payload]  # type: ignore[misc]

    def history(self, unit_id: int) -> EngineHistory:
        where = f"GET /engines/{unit_id}/history"
        payload = _require(self._request("GET", f"/engines/{unit_id}/history"), EngineHistory.__annotations__, where)
        if not isinstance(payload["rows"], list):
            raise ApiResponseError(f"{where}: 'rows' is not a list")
        return payload  # type: ignore[return-value]

    def predictions(self, unit_id: int) -> EnginePredictions:
        where = f"GET /engines/{unit_id}/predictions"
        payload = _require(
            self._request("GET", f"/engines/{unit_id}/predictions"), EnginePredictions.__annotations__, where
        )
        if not isinstance(payload["points"], list):
            raise ApiResponseError(f"{where}: 'points' is not a list")
        for point in payload["points"]:
            _require(point, PredictionPoint.__annotations__, where)
        return payload  # type: ignore[return-value]

    def predict_rul(self, history: list[dict[str, Any]]) -> RulPrediction:
        if not history:
            raise ValueError("history must contain at least one row")
        payload = self._request("POST", "/predict/rul", json={"history": history})
        return _require(payload, RulPrediction.__annotations__, "POST /predict/rul")  # type: ignore[return-value]
