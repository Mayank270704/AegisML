"""AegisML Streamlit dashboard ("titanium hangar" theme). Talks to the AegisML API over HTTP only.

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
import streamlit.components.v1 as components  # noqa: E402

from dashboard.bands import BandPolicy, load_band_policy  # noqa: E402
from dashboard.client import AegisClient, ApiError, base_url_from_env  # noqa: E402
from dashboard.engine_hero import engine_hero_html  # noqa: E402
from dashboard.theme import (  # noqa: E402
    BAND_COLOURS, BAND_ORDER, BAND_SYMBOLS, GAUGE_MAX, START_COMMAND, STEEL, TITANIUM,
    band_label, band_policy_text, count_tiles_html, footer_html, global_css, jitter, masthead_html,
    plotly_layout, spec_plate_html, warnings_html,
)
from dashboard.upload import CSV_COLUMNS, SENSOR_COLUMNS, UploadError, parse_engine_csv  # noqa: E402

# The disclaimer text is the DISCLAIMER constant in dashboard/theme.py; masthead_html and footer_html render it
# in every page state, including when the API is down.
CACHE_TTL = 60
HERO_HEIGHT = 440
CHART_CONFIG = {"displayModeBar": False}

st.set_page_config(page_title="AegisML: estimated remaining cycles", layout="wide",
                   initial_sidebar_state="collapsed")


# ------------------------------------------------------------------------------ cached API calls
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
    """Latest estimate per engine (last point of /engines/{id}/predictions), lowest first."""
    urgent, investigate = band_thresholds
    policy = BandPolicy(urgent=urgent, investigate=investigate)
    records = []
    for eng in fetch_engines(base_url):
        rec: dict[str, Any] = {"Engine": eng["unit_id"], "Review band": None,
                               "Estimated remaining cycles": None, "Cycles": eng["n_cycles"],
                               "Last cycle": eng["last_cycle"], "Error": None}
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


# ----------------------------------------------------------------------------------- page pieces
def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def refresh_button(key: str) -> None:
    if st.button("Refresh", key=key, help="Reload everything from the API (clears the 60 s cache)"):
        st.cache_data.clear()
        st.rerun()


def api_down(base_url: str, error: str, policy_text: str) -> None:
    """Page state when the API cannot be reached: masthead, disclaimer, how to start it, refresh."""
    html_block(masthead_html(online=False))
    st.error(f"The AegisML API at {base_url} is not reachable, so no estimates can be shown. "
             f"Start it from the repository root, then press Refresh.\n\nDetails: `{error.replace('`', '')}`")
    st.code(START_COMMAND, language="text")
    refresh_button("refresh-down")
    html_block(footer_html(policy_text))
    st.stop()


def band_zones(fig: go.Figure, policy: BandPolicy, top: float, axis: str = "y") -> None:
    """Shade the review bands with low-opacity band colours (named in words on the trend chart; on the fleet
    strip the y-axis labels name them)."""
    zones = ((0, policy.urgent, "urgent review"), (policy.urgent, policy.investigate, "investigate"),
             (policy.investigate, top, "monitor"))
    for lo, hi, band in zones:
        if lo >= top:
            continue
        hi = min(hi, top)
        if axis == "y":
            fig.add_hrect(y0=lo, y1=hi, fillcolor=BAND_COLOURS[band], opacity=0.07, line_width=0, layer="below",
                          annotation_text=band_label(band), annotation_position="top right",
                          annotation_font=dict(color=STEEL, size=12))
        else:
            fig.add_vrect(x0=lo, x1=hi, fillcolor=BAND_COLOURS[band], opacity=0.07, line_width=0, layer="below")


def trend_chart(preds: dict, policy: BandPolicy) -> go.Figure:
    points = sorted(preds["points"], key=lambda p: p["cycle"])
    cycles = [p["cycle"] for p in points]
    values = [p["predicted_rul"] for p in points]
    bench = preds.get("benchmark_terminal_rul")
    top = max([*values, bench or 0, policy.investigate * 1.2]) * 1.08
    fig = go.Figure()
    band_zones(fig, policy, top)
    fig.add_scatter(x=cycles, y=values, mode="lines", name="Estimated remaining cycles",
                    line=dict(color=TITANIUM, width=2),
                    hovertemplate="Cycle %{x}<br>Estimated remaining cycles: %{y:.1f}<extra></extra>")
    if bench is not None and cycles:
        fig.add_scatter(x=[cycles[-1]], y=[bench], mode="markers", name="Benchmark label (comparison only)",
                        marker=dict(symbol="diamond-open", size=13, color=TITANIUM, line=dict(width=2)),
                        hovertemplate="Benchmark label at cycle %{x}: %{y} cycles<extra></extra>")
    fig.update_layout(**plotly_layout(360))
    fig.update_xaxes(title_text="Cycle")
    fig.update_yaxes(title_text="Estimated remaining cycles", range=[0, top])
    return fig


def sensor_chart(history: pd.DataFrame, sensor: str) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=history["cycle"], y=history[sensor], mode="lines", name=sensor,
                    line=dict(color=BAND_COLOURS["monitor"], width=1.5),
                    hovertemplate=f"Cycle %{{x}}<br>{sensor}: %{{y:.4g}}<extra></extra>")
    layout = plotly_layout(200)
    layout["title"] = dict(text=sensor, font=dict(color=TITANIUM, size=14), x=0, xanchor="left")
    layout["showlegend"] = False
    fig.update_layout(**layout)
    return fig


def fleet_strip(fleet: pd.DataFrame, policy: BandPolicy) -> go.Figure:
    """Every engine on the 0-200 scale, one row per band, a different marker shape per band."""
    rows = {band: i for i, band in enumerate(BAND_ORDER)}
    ok = fleet.dropna(subset=["Estimated remaining cycles", "Review band"])
    top = max(float(GAUGE_MAX), float(ok["Estimated remaining cycles"].max() or 0) * 1.02) if len(ok) else GAUGE_MAX
    fig = go.Figure()
    band_zones(fig, policy, top, axis="x")
    for band in BAND_ORDER:
        part = ok[ok["Review band"] == band]
        if part.empty:
            continue
        fig.add_scatter(
            x=part["Estimated remaining cycles"], y=[rows[band] + jitter(int(u)) for u in part["Engine"]],
            mode="markers", name=band_label(band), customdata=part["Engine"],
            marker=dict(symbol=BAND_SYMBOLS[band], size=9, color=BAND_COLOURS[band], line=dict(width=0)),
            hovertemplate="Engine %{customdata}<br>%{x:.0f} estimated remaining cycles<extra>" + band_label(band)
                          + "</extra>")
    layout = plotly_layout(240)
    layout["yaxis"] = {**layout["yaxis"], "tickvals": list(rows.values()), "range": [-0.6, 2.6],
                       "ticktext": [band_label(b) for b in BAND_ORDER], "showgrid": False}
    layout["showlegend"] = False  # the y-axis names each band; marker shape and colour repeat it
    fig.update_layout(**layout)
    fig.update_xaxes(range=[0, top], title_text="Estimated remaining cycles")
    return fig


def show_validation_metrics(metrics: Any) -> None:
    if isinstance(metrics, dict) and metrics and all(not isinstance(v, (dict, list)) for v in metrics.values()):
        st.dataframe(pd.DataFrame({"metric": list(metrics), "value": [str(v) for v in metrics.values()]}),
                     hide_index=True)
    elif metrics:
        st.json(metrics, expanded=False)
    else:
        st.caption("The API returned no validation metrics.")


def estimate_summary(result: dict, policy: BandPolicy) -> None:
    """Compact text result for an uploaded CSV (number, band in words, warnings)."""
    rul = float(result["predicted_rul"])
    band = policy.band(rul)
    st.markdown(f"### {rul:.0f} estimated remaining cycles")
    st.markdown(f"Review band: **{band_label(band)}** (prototype policy, not validated maintenance thresholds). "
                f"Model {result['model_id']}, {result['cycles_used']} cycles used, last cycle {result['last_cycle']}.")
    html_block(warnings_html(result.get("warnings") or []))


# -------------------------------------------------------------------------------------------- page
html_block(global_css())
base_url = base_url_from_env()
policy = load_band_policy()
policy_text = band_policy_text(policy.urgent, policy.investigate)

try:
    health = fetch_health(base_url)
except ApiError as exc:
    api_down(base_url, str(exc), policy_text)

model_info: dict | None = None
model_error: str | None = None
try:
    model_info = fetch_model_info(base_url)
except ApiError as exc:
    model_error = str(exc)

html_block(masthead_html(online=bool(health.get("model_loaded")), model_id=(model_info or {}).get("model_id")))
if not health.get("model_loaded"):
    st.warning("The API is running but reports that no model is loaded, so estimates are unavailable.")
if model_error:
    st.error(f"Model information could not be loaded: {model_error}")

try:
    engines = fetch_engines(base_url)
except ApiError as exc:
    engines = []
    st.error(f"The engine list could not be loaded: {exc}")

# Engine selector and refresh, one row (Streamlit stacks the columns on phones)
selected: int | None = None
sel_col, refresh_col = st.columns([5, 1], vertical_alignment="bottom")
with sel_col:
    if engines:
        by_id = {e["unit_id"]: e for e in engines}
        selected = st.selectbox("Engine", options=list(by_id),
                                format_func=lambda u: f"Engine {u} ({by_id[u]['n_cycles']} cycles observed)")
    else:
        st.caption("The API returned no demo engines. Check that data/raw holds the C-MAPSS test files.")
with refresh_col:
    refresh_button("refresh")

if selected is not None:
    # Hero: hangar scene with the exploding engine, and the estimate panel with the arc gauge
    try:
        latest = fetch_engine_rul(base_url, selected)
        rul = float(latest["predicted_rul"])
        band = policy.band(rul)
        components.html(engine_hero_html(f"Engine {selected}", rul, band, policy_text,
                                         policy.urgent, policy.investigate), height=HERO_HEIGHT)
        st.caption(f"Estimate from model {latest['model_id']} using {latest['cycles_used']} cycles of history "
                   f"(last cycle {latest['last_cycle']}).")
        html_block(warnings_html(latest.get("warnings") or []))
    except ApiError as exc:
        st.error(f"No estimate could be loaded for engine {selected}: {exc}")

    # Trend
    st.markdown("## Estimated remaining cycles over time")
    try:
        preds = fetch_predictions(base_url, selected)
        if preds["points"]:
            st.plotly_chart(trend_chart(preds, policy), config=CHART_CONFIG)
            if preds.get("benchmark_terminal_rul") is not None:
                st.caption("Each point uses only the history up to that cycle. The open diamond is the benchmark "
                           "label published for this engine's last recorded cycle, shown for comparison only.")
        else:
            st.caption("The API returned no estimates for this engine.")
    except ApiError as exc:
        st.error(str(exc))

    # Sensors, small multiples in two columns
    st.markdown("## Sensor readings")
    try:
        hist = pd.DataFrame(fetch_history(base_url, selected)["rows"])
        options = [c for c in SENSOR_COLUMNS if c in hist.columns]
        model_sensors = (model_info or {}).get("sensors") or []
        default = [s for s in model_sensors if s in options][:4] or options[:4]
        chosen = st.multiselect("Sensors", options=options, default=default,
                                help="Default: the first four sensors the model uses")
        if hist.empty or "cycle" not in hist.columns:
            st.caption("The API returned no history rows for this engine.")
        elif not chosen:
            st.caption("Choose at least one sensor.")
        else:
            hist = hist.sort_values("cycle")
            for i in range(0, len(chosen), 2):
                cols = st.columns(2)
                for col, sensor in zip(cols, chosen[i:i + 2]):
                    with col:
                        st.plotly_chart(sensor_chart(hist, sensor), config=CHART_CONFIG)
    except ApiError as exc:
        st.error(str(exc))

# Fleet
st.markdown("## Fleet")
st.caption("Latest estimate for every demo engine, lowest estimated remaining cycles first. "
           f"Cached for {CACHE_TTL} s. {policy_text}")
try:
    with st.spinner("Loading fleet estimates from the API"):
        fleet = fetch_fleet(base_url, (policy.urgent, policy.investigate))
    if fleet.empty:
        st.caption("The API returned no engines.")
    else:
        html_block(count_tiles_html(fleet["Review band"].value_counts().to_dict()))
        st.plotly_chart(fleet_strip(fleet, policy), config=CHART_CONFIG)
        table = fleet[["Engine", "Review band", "Estimated remaining cycles", "Cycles", "Last cycle"]].copy()
        table["Review band"] = table["Review band"].map(lambda b: band_label(b) if isinstance(b, str) else None)
        st.dataframe(table, hide_index=True,
                     column_config={"Estimated remaining cycles": st.column_config.NumberColumn(format="%.0f")})
        failed = fleet[fleet["Error"].notna()]
        if not failed.empty:
            st.warning(f"{len(failed)} engine(s) could not be estimated: {failed['Error'].iloc[0]}")
except ApiError as exc:
    st.error(str(exc))

# Upload
with st.expander("Get an estimate from your own CSV (one engine)"):
    st.caption(f"A CSV with a header row and the {len(CSV_COLUMNS)} C-MAPSS columns (unit_id, cycle, "
               "setting_1 to setting_3, sensor_1 to sensor_21) for a single engine. unit_id may be left out; "
               "it is not sent. Rows are sorted by cycle before sending.")
    upload = st.file_uploader("Engine history CSV", type=["csv"])
    if upload is not None:
        try:
            rows = parse_engine_csv(upload)
        except UploadError as exc:
            st.error(str(exc))
        else:
            st.caption(f"{len(rows)} rows read, cycles {rows[0]['cycle']} to {rows[-1]['cycle']}.")
            if st.button("Get estimate"):
                try:
                    estimate_summary(get_client(base_url).predict_rul(rows), policy)
                except ApiError as exc:
                    st.error(str(exc))

# Model
st.markdown("## Model")
if model_info:
    html_block(spec_plate_html(model_info))
    if model_info.get("serving_note"):
        st.caption(model_info["serving_note"])
    with st.expander("Validation metrics, as reported by the API"):
        show_validation_metrics(model_info.get("validation_metrics"))
else:
    st.caption("Model information is not available.")

html_block(footer_html(policy_text))
