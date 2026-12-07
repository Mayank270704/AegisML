"""AegisML Streamlit dashboard. Talks to the AegisML API over HTTP only.

Run (API first):
    uvicorn aegisml.serving.api:app --app-dir src --port 8000
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from dashboard.bands import INVESTIGATE, MONITOR, URGENT, BandPolicy, load_band_policy  # noqa: E402
from dashboard.client import AegisClient, ApiError, base_url_from_env  # noqa: E402
from dashboard.upload import CSV_COLUMNS, SENSOR_COLUMNS, UploadError, parse_engine_csv  # noqa: E402

CACHE_TTL = 60
FALLBACK_DISCLAIMER = (
    "Research prototype trained on simulated NASA C-MAPSS data. Figures are model estimates "
    "of remaining cycles with substantial uncertainty; they are not a basis for maintenance decisions."
)
BAND_COLOURS = {URGENT: "red", INVESTIGATE: "orange", MONITOR: "blue"}
LINE_COLOUR = "#2a6fdb"
BENCHMARK_COLOUR = "#c2410c"
GUIDE_COLOUR = "#8a8f98"

st.set_page_config(page_title="AegisML dashboard", layout="wide")


# ------------------------------------------------------------- cached calls
@st.cache_resource
def get_client(base_url: str) -> AegisClient:
    return AegisClient(base_url)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_health(base_url: str) -> dict:
    return get_client(base_url).health()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_model_info(base_url: str) -> dict:
    return get_client(base_url).model_info()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_engines(base_url: str) -> list[dict]:
    return get_client(base_url).engines()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_history(base_url: str, unit_id: int) -> dict:
    return get_client(base_url).history(unit_id)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_predictions(base_url: str, unit_id: int) -> dict:
    return get_client(base_url).predictions(unit_id)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_engine_rul(base_url: str, unit_id: int) -> dict:
    """Latest estimate for a stored engine: its full history sent to POST /predict/rul."""
    rows = fetch_history(base_url, unit_id)["rows"]
    return get_client(base_url).predict_rul(rows)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_fleet(base_url: str, band_thresholds: tuple[float, float]) -> pd.DataFrame:
    urgent, investigate = band_thresholds
    policy = BandPolicy(urgent=urgent, investigate=investigate)
    records = []
    for eng in fetch_engines(base_url):
        rec: dict[str, Any] = {
            "Engine": eng["unit_id"],
            "Cycles": eng["n_cycles"],
            "Last cycle": eng["last_cycle"],
            "Estimated remaining cycles": None,
            "Review band": None,
            "Error": None,
        }
        try:
            points = fetch_predictions(base_url, eng["unit_id"])["points"]
            if points:
                latest = max(points, key=lambda p: p["cycle"])
                rec["Estimated remaining cycles"] = float(latest["predicted_rul"])
                rec["Review band"] = policy.band(latest["predicted_rul"])
        except (ApiError, ValueError) as exc:
            rec["Error"] = str(exc)
        records.append(rec)
    df = pd.DataFrame.from_records(records)
    if df.empty:
        return df
    return df.sort_values("Estimated remaining cycles", ascending=True, na_position="last").reset_index(drop=True)


# ------------------------------------------------------------------ helpers
def band_label(band: str) -> str:
    return f"**:{BAND_COLOURS.get(band, 'gray')}[{band}]**"


def band_markdown(band: str) -> str:
    return f"Review band: {band_label(band)}"


def render_estimate(result: dict, policy: BandPolicy, source: str) -> None:
    rul = float(result["predicted_rul"])
    left, right = st.columns([1, 2])
    with left:
        st.metric(
            "Estimated remaining cycles",
            f"{rul:.0f}",
            help=(f"Model estimate from {source}. Point estimate only; "
                  "actual remaining cycles can differ substantially."),
        )
        st.markdown(band_markdown(policy.band(rul)))
        st.caption(
            f"Model {result['model_id']} | cycles used: {result['cycles_used']} | last cycle: {result['last_cycle']}"
        )
    with right:
        warnings = result.get("warnings") or []
        if warnings:
            st.markdown("**Warnings from the API**")
            for w in warnings:
                st.warning(w)
        else:
            st.caption("No warnings returned by the API for this request.")
    st.caption(policy.describe())


def rul_chart(preds: dict, policy: BandPolicy) -> go.Figure:
    points = sorted(preds["points"], key=lambda p: p["cycle"])
    cycles = [p["cycle"] for p in points]
    fig = go.Figure()
    fig.add_scatter(
        x=cycles,
        y=[p["predicted_rul"] for p in points],
        mode="lines",
        name="Estimated remaining cycles",
        line=dict(width=2, color=LINE_COLOUR),
        hovertemplate="Cycle %{x}<br>Estimated remaining cycles: %{y:.1f}<extra></extra>",
    )
    for value, name in ((policy.urgent, "urgent review"), (policy.investigate, "investigate")):
        fig.add_hline(
            y=value,
            line=dict(color=GUIDE_COLOUR, width=1, dash="dot"),
            annotation_text=f"{name} <= {value:g} (prototype)",
            annotation_position="top left",
            annotation_font_color=GUIDE_COLOUR,
        )
    bench = preds.get("benchmark_terminal_rul")
    if bench is not None and cycles:
        fig.add_scatter(
            x=[cycles[-1]],
            y=[bench],
            mode="markers+text",
            name="benchmark label",
            text=["benchmark label"],
            textposition="top center",
            marker=dict(symbol="diamond", size=11, color=BENCHMARK_COLOUR, line=dict(width=2, color="white")),
            hovertemplate="Benchmark label at cycle %{x}: %{y} cycles<extra></extra>",
        )
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Cycle",
        yaxis_title="Estimated remaining cycles",
        hovermode="closest",
        showlegend=bench is not None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_yaxes(rangemode="tozero", gridcolor="rgba(128,128,128,0.15)")
    fig.update_xaxes(gridcolor="rgba(128,128,128,0.15)")
    return fig


def sensor_chart(history: pd.DataFrame, sensors: list[str]) -> go.Figure:
    # Small multiples: sensors have very different scales, so each gets its own y-axis.
    fig = make_subplots(rows=len(sensors), cols=1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=sensors)
    for i, sensor in enumerate(sensors, start=1):
        fig.add_scatter(
            x=history["cycle"],
            y=history[sensor],
            mode="lines",
            name=sensor,
            line=dict(width=2, color=LINE_COLOUR),
            hovertemplate=f"Cycle %{{x}}<br>{sensor}: %{{y:.4g}}<extra></extra>",
            row=i,
            col=1,
        )
    fig.update_layout(height=150 * len(sensors) + 60, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
    fig.update_xaxes(title_text="Cycle", row=len(sensors), col=1)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    return fig


def show_validation_metrics(metrics: Any) -> None:
    if isinstance(metrics, dict) and metrics and all(not isinstance(v, (dict, list)) for v in metrics.values()):
        st.dataframe(
            pd.DataFrame({"metric": list(metrics), "value": [str(v) for v in metrics.values()]}),
            hide_index=True,
        )
    elif metrics:
        st.json(metrics, expanded=False)
    else:
        st.caption("No validation metrics returned.")


# --------------------------------------------------------------------- page
base_url = base_url_from_env()
policy = load_band_policy()

st.title("AegisML: estimated remaining cycles")
disclaimer_slot = st.empty()
disclaimer_slot.info(FALLBACK_DISCLAIMER)
st.caption(f"Review bands: {policy.describe()}")

# Sidebar: API status, model info, engine selector
with st.sidebar:
    st.header("API status")
    st.caption(f"Base URL: `{base_url}` (set AEGISML_API_URL to change)")
    if st.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()
    try:
        health = fetch_health(base_url)
    except ApiError as exc:
        health = None
        st.error(str(exc))
    if health:
        status_text = f"status: {health['status']} | version: {health['version']}"
        if health["status"] == "ok" and health["model_loaded"]:
            st.success(status_text)
        else:
            st.warning(status_text)
        if not health["model_loaded"]:
            st.warning("The API reports that no model is loaded; estimates are unavailable.")

    model_info: dict | None = None
    if health:
        st.header("Model")
        try:
            model_info = fetch_model_info(base_url)
        except ApiError as exc:
            st.error(str(exc))
    if model_info:
        st.markdown(f"**{model_info['model_name']}**  \n`{model_info['model_id']}`")
        st.caption(
            f"Trained at: {model_info['trained_at']}  \n"
            f"Feature version: {model_info['feature_version']} | features: {model_info['n_features']} | "
            f"RUL cap: {model_info['cap']}"
        )
        st.markdown("Validation metrics (as reported by the API)")
        show_validation_metrics(model_info["validation_metrics"])
        if model_info.get("serving_note"):
            st.caption(model_info["serving_note"])

    engines: list[dict] = []
    if health:
        st.header("Engine")
        try:
            engines = fetch_engines(base_url)
        except ApiError as exc:
            st.error(str(exc))
    selected: int | None = None
    if engines:
        by_id = {e["unit_id"]: e for e in engines}
        selected = st.selectbox(
            "Engine",
            options=list(by_id),
            format_func=lambda uid: f"Engine {uid} ({by_id[uid]['n_cycles']} cycles)",
        )

if not health:
    st.error(f"The AegisML API at {base_url} is not reachable, so nothing can be shown. "
             "Start the API and press Refresh.")
    st.stop()

# Selected engine: latest estimate, charts
if selected is not None:
    st.header(f"Engine {selected}")
    try:
        latest = fetch_engine_rul(base_url, selected)
        if latest.get("disclaimer"):
            disclaimer_slot.info(latest["disclaimer"])
        render_estimate(latest, policy, "POST /predict/rul on this engine's full stored history")
    except ApiError as exc:
        st.error(f"Could not get an estimate for engine {selected}: {exc}")

    st.subheader("Estimated remaining cycles over time")
    try:
        preds = fetch_predictions(base_url, selected)
        if preds["points"]:
            st.plotly_chart(rul_chart(preds, policy))
            if preds.get("benchmark_terminal_rul") is not None:
                st.caption(
                    "Benchmark label: the remaining-cycles label published with the benchmark for this engine's "
                    "last recorded cycle, returned by the API for comparison only."
                )
        else:
            st.caption("The API returned no prediction points for this engine.")
        if preds.get("disclaimer"):
            st.caption(f"API note: {preds['disclaimer']}")
    except ApiError as exc:
        st.error(str(exc))

    st.subheader("Sensor readings")
    try:
        hist = pd.DataFrame(fetch_history(base_url, selected)["rows"])
        options = [c for c in SENSOR_COLUMNS if c in hist.columns]
        model_sensors = (model_info or {}).get("sensors") or []
        default = [s for s in model_sensors if s in options][:4] or options[:4]
        chosen = st.multiselect("Sensors", options=options, default=default, help="Default: first 4 model sensors")
        if hist.empty or "cycle" not in hist.columns:
            st.caption("No history rows returned for this engine.")
        elif chosen:
            st.plotly_chart(sensor_chart(hist.sort_values("cycle"), chosen))
        else:
            st.caption("Select at least one sensor.")
    except ApiError as exc:
        st.error(str(exc))

# Fleet overview
st.header("Fleet overview")
st.caption(
    "Latest estimate per engine (last point of /engines/{id}/predictions), lowest estimated remaining cycles first. "
    f"Cached for {CACHE_TTL} s."
)
try:
    with st.spinner("Loading fleet estimates from the API..."):
        fleet = fetch_fleet(base_url, (policy.urgent, policy.investigate))
    if fleet.empty:
        st.caption("No engines returned by the API.")
    else:
        if fleet["Error"].isna().all():
            fleet = fleet.drop(columns="Error")
        counts = fleet["Review band"].value_counts()
        st.markdown(
            " | ".join(f"{band_label(b)}: {int(counts.get(b, 0))}" for b in (URGENT, INVESTIGATE, MONITOR))
        )
        st.dataframe(
            fleet,
            hide_index=True,
            column_config={
                "Estimated remaining cycles": st.column_config.NumberColumn(format="%.0f"),
            },
        )
except ApiError as exc:
    st.error(str(exc))

# Optional upload
with st.expander("Estimate from an uploaded CSV (one engine)"):
    st.caption(
        f"CSV with a header row and the {len(CSV_COLUMNS)} columns {CSV_COLUMNS[0]}, {CSV_COLUMNS[1]}, "
        "setting_1..setting_3, sensor_1..sensor_21 for a single engine. unit_id may be omitted; it is not sent. "
        "Rows are sorted by cycle before sending."
    )
    upload = st.file_uploader("Engine history CSV", type=["csv"])
    if upload is not None:
        try:
            rows = parse_engine_csv(upload)
        except UploadError as exc:
            st.error(str(exc))
        else:
            st.caption(f"{len(rows)} rows parsed (cycles {rows[0]['cycle']} to {rows[-1]['cycle']}).")
            if st.button("Send to /predict/rul"):
                try:
                    result = get_client(base_url).predict_rul(rows)
                except ApiError as exc:
                    st.error(str(exc))
                else:
                    render_estimate(result, policy, "POST /predict/rul on the uploaded history")
                    if result.get("disclaimer"):
                        st.info(result["disclaimer"])
