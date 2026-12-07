"""Visual system for the AegisML dashboard ("titanium hangar"): palette, CSS and small HTML builders.

Pure functions only (no Streamlit import), so everything here can be unit-tested. Every string that
comes from the API or the user is HTML-escaped before it is placed in markup.
"""
from __future__ import annotations

import html
import math
from typing import Any

DISCLAIMER = "Research prototype on simulated C-MAPSS data. Not for maintenance decisions."
START_COMMAND = "uvicorn aegisml.serving.api:app --app-dir src --port 8000"
GAUGE_MAX = 200  # cycles shown on the arc gauge and the fleet strip

# --------------------------------------------------------------------------------------- palette
HANGAR = "#12171C"
SPOTLIGHT = "#1D252D"
ALLOY_TOP = "#232B33"
ALLOY_BOTTOM = "#1A2027"
EDGE = "#2E3842"
TITANIUM = "#E4E8EC"
STEEL = "#9AA7B3"
ACCENT = "#6CC3E8"
ONLINE = "#5CCB8F"  # status dot only (always paired with words)

BAND_COLOURS = {"urgent review": "#FF6B5E", "investigate": "#F4B23E", "monitor": "#6CC3E8"}
BAND_GLYPHS = {"urgent review": "▲", "investigate": "◆", "monitor": "●"}  # shape cue
BAND_SYMBOLS = {"urgent review": "triangle-up", "investigate": "diamond", "monitor": "circle"}  # Plotly
BAND_ORDER = ("urgent review", "investigate", "monitor")

FONT_DISPLAY = "'Saira Semi Condensed', 'Arial Narrow', sans-serif"
FONT_BODY = "Manrope, 'Segoe UI', sans-serif"
GOOGLE_FONTS_URL = ("https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600"
                    "&family=Saira+Semi+Condensed:wght@500;600&display=swap")


def esc(value: Any) -> str:
    """HTML-escape any value for text or attribute context."""
    return html.escape(str(value), quote=True)


def band_label(band: str) -> str:
    """Band name in words, sentence case ("urgent review" -> "Urgent review")."""
    return band[:1].upper() + band[1:] if band else ""


def band_colour(band: str) -> str:
    return BAND_COLOURS.get(band, STEEL)


def band_policy_text(urgent: float, investigate: float) -> str:
    """The sentence that labels the review bands wherever they appear."""
    return (f"Review bands are a prototype policy, not validated maintenance thresholds: urgent review at "
            f"{urgent:g} or fewer estimated remaining cycles, investigate up to {investigate:g}, "
            f"monitor above {investigate:g}.")


def contrast_ratio(fg: str, bg: str) -> float:
    """WCAG 2.x contrast ratio between two #RRGGBB colours."""
    def lum(h: str) -> float:
        h = h.lstrip("#")
        c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(fg), lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# ------------------------------------------------------------------------------------------- CSS
def css_variables() -> str:
    return f"""
  --hangar: {HANGAR}; --spotlight: {SPOTLIGHT}; --alloy-top: {ALLOY_TOP}; --alloy-bottom: {ALLOY_BOTTOM};
  --edge: {EDGE}; --titanium: {TITANIUM}; --steel: {STEEL}; --accent: {ACCENT}; --online: {ONLINE};
  --urgent: {BAND_COLOURS['urgent review']}; --investigate: {BAND_COLOURS['investigate']};
  --monitor: {BAND_COLOURS['monitor']};
  --alloy: linear-gradient(180deg, var(--alloy-top), var(--alloy-bottom));
  --machined: inset 0 1px 0 rgba(255, 255, 255, .08);
  --chrome: linear-gradient(180deg, #F5F7F9, #9AA7B3);
  --font-display: {FONT_DISPLAY}; --font-body: {FONT_BODY};"""


def global_css() -> str:
    """Page-level CSS injected once with st.markdown(..., unsafe_allow_html=True)."""
    return f"""<style>
:root {{{css_variables()}
}}
.stApp {{
  background-color: var(--hangar);
  background-image:
    radial-gradient(ellipse 75% 420px at 50% 300px, var(--spotlight) 0%, rgba(29, 37, 45, 0) 100%),
    repeating-linear-gradient(180deg, rgba(255, 255, 255, .015) 0 1px, rgba(255, 255, 255, 0) 1px 3px);
  color: var(--titanium);
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stHeaderActionElements"],
[data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {{ display: none !important; }}
[data-testid="stMainBlockContainer"], .block-container {{ max-width: 1180px; padding-top: 2.25rem; }}

body, .stApp, .stMarkdown, button, input, select, textarea {{ font-family: var(--font-body); }}
:where(.stApp) p, :where(.stApp) li {{ font-size: 16px; line-height: 1.55; }}
.stApp h2 {{ font-family: var(--font-display); font-weight: 600; font-size: 28px; line-height: 1.2;
  color: var(--titanium); letter-spacing: .01em; margin: 2.5rem 0 .25rem; padding: 0; }}
.stApp h3 {{ font-family: var(--font-display); font-weight: 500; font-size: 20px; color: var(--titanium); }}
[data-testid="stCaptionContainer"], .stCaption, small {{ color: var(--steel) !important; font-size: 14px; }}
code {{ font-size: 14px; }}

:focus-visible, button:focus-visible, a:focus-visible, input:focus-visible, [tabindex]:focus-visible,
summary:focus-visible {{ outline: 2px solid var(--accent) !important; outline-offset: 2px !important; }}

.stButton > button, [data-testid="stFormSubmitButton"] > button {{
  background: linear-gradient(180deg, #2B3540, #1F262E); color: var(--titanium);
  border: 1px solid #3A4651; box-shadow: var(--machined); border-radius: 8px;
  font-family: var(--font-body); font-weight: 600; font-size: 16px; min-height: 44px;
}}
.stButton > button:hover {{ border-color: var(--accent); color: var(--titanium); }}
[data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {{
  background: var(--alloy-bottom); border-color: var(--edge); border-radius: 8px; }}
[data-baseweb="tag"] {{ background: #2B3540 !important; border: 1px solid #3A4651; border-radius: 8px !important; }}
[data-baseweb="tag"] span, [data-baseweb="tag"] svg {{ color: var(--titanium) !important; }}
[data-testid="stExpander"] details {{
  background: var(--alloy); border: 1px solid var(--edge); border-radius: 14px; box-shadow: var(--machined); }}
[data-testid="stExpander"] summary p {{ font-weight: 600; }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--edge); border-radius: 14px; overflow: hidden; }}
[data-testid="stCode"] pre, .stCode pre {{ background: var(--alloy-bottom) !important; border: 1px solid var(--edge);
  border-radius: 8px; }}

.ag-panel {{ background: var(--alloy); border: 1px solid var(--edge); box-shadow: var(--machined);
  border-radius: 14px; padding: 18px 22px; }}
.ag-masthead {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 24px;
  flex-wrap: wrap; padding-bottom: 18px; border-bottom: 1px solid var(--edge); }}
.ag-brand {{ max-width: 640px; }}
.ag-wordmark {{ font-family: var(--font-display) !important; font-weight: 600 !important; font-size: 44px !important;
  line-height: 1 !important; margin: 0 0 8px !important; padding: 0 !important; color: var(--titanium);
  background-image: var(--chrome); -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; letter-spacing: .01em; }}
.ag-tagline {{ margin: 0 !important; color: var(--steel); font-size: 16px !important; }}
.ag-status {{ display: flex; flex-direction: column; align-items: flex-end; gap: 4px; }}
.ag-pill {{ display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 999px;
  background: var(--alloy); border: 1px solid var(--edge); box-shadow: var(--machined);
  font-size: 14px; font-weight: 600; color: var(--titanium); }}
.ag-dot {{ width: 9px; height: 9px; border-radius: 50%; background: var(--online);
  box-shadow: 0 0 0 3px rgba(92, 203, 143, .18); }}
.ag-pill.is-down .ag-dot {{ background: var(--urgent); box-shadow: 0 0 0 3px rgba(255, 107, 94, .18); }}
.ag-model-id {{ font-size: 14px; color: var(--steel); }}
.ag-disclaimer {{ margin: 16px 0 8px; padding: 12px 18px; border-radius: 8px; background: var(--alloy);
  border: 1px solid var(--edge); border-left: 4px solid var(--investigate); box-shadow: var(--machined); }}
.ag-disclaimer p {{ margin: 0 !important; font-weight: 500; color: var(--titanium); }}
.ag-warnings {{ border-left: 4px solid var(--investigate); padding: 14px 20px; }}
.ag-warnings-title {{ margin: 0 0 6px !important; padding: 0 !important; font-size: 16px !important;
  font-family: var(--font-body) !important; font-weight: 600 !important; }}
.ag-warnings ul {{ margin: 0; padding-left: 1.1rem; }}
.ag-warnings li {{ color: var(--titanium); font-size: 14px !important; margin: 2px 0; }}
.ag-quiet {{ color: var(--steel); font-size: 14px !important; margin: 0; }}
.ag-tiles {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 8px 0 4px; }}
.ag-tile {{ padding: 16px 20px; }}
.ag-tile-num {{ font-family: var(--font-display); font-weight: 600; font-size: 44px !important;
  line-height: 1 !important; font-variant-numeric: tabular-nums; margin: 0 0 6px !important; }}
.ag-tile-name {{ margin: 0 !important; font-weight: 600; font-size: 16px !important; color: var(--titanium); }}
.ag-glyph {{ display: inline-block; width: 1.1em; }}
.ag-plate {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 0;
  padding: 0; overflow: hidden; }}
.ag-plate div {{ padding: 14px 20px; border-right: 1px solid var(--edge); border-bottom: 1px solid var(--edge); }}
.ag-plate dt {{ color: var(--steel); font-size: 14px; margin: 0 0 4px; }}
.ag-plate dd {{ margin: 0; color: var(--titanium); font-weight: 600; font-size: 16px; overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums; }}
.ag-footer {{ margin-top: 48px; padding-top: 18px; border-top: 1px solid var(--edge); }}
.ag-footer p {{ margin: 0 0 6px !important; font-size: 14px !important; color: var(--steel); }}
.ag-footer p.ag-footer-disclaimer {{ color: var(--titanium); font-weight: 500; }}
@media (max-width: 640px) {{
  .ag-masthead {{ align-items: flex-start; }}
  .ag-status {{ align-items: flex-start; }}
  .ag-wordmark {{ font-size: 36px !important; }}
  .ag-tiles {{ gap: 8px; }}
  .ag-tile {{ padding: 12px; }}
  .ag-tile-num {{ font-size: 28px !important; }}
  .ag-tile-name {{ font-size: 14px !important; }}
}}
</style>"""


# -------------------------------------------------------------------------------- HTML builders
def masthead_html(online: bool, model_id: str | None = None) -> str:
    """Wordmark, one-line description, API status pill, and the disclaimer strip right under it."""
    if online:
        pill = '<span class="ag-pill" role="status"><span class="ag-dot" aria-hidden="true"></span>' \
               'API online, model loaded</span>'
        model = f'<span class="ag-model-id">Model {esc(model_id)}</span>' if model_id else ""
    else:
        pill = '<span class="ag-pill is-down" role="status"><span class="ag-dot" aria-hidden="true"></span>' \
               'API not reachable</span>'
        model = '<span class="ag-model-id">No model information</span>'
    return (
        '<header class="ag-masthead"><div class="ag-brand">'
        '<h1 class="ag-wordmark">AegisML</h1>'
        '<p class="ag-tagline">Estimated remaining cycles for simulated turbofan engines, NASA C-MAPSS FD001</p>'
        f'</div><div class="ag-status">{pill}{model}</div></header>'
        f'{disclaimer_html()}'
    )


def disclaimer_html() -> str:
    return f'<aside class="ag-disclaimer" role="note"><p>{esc(DISCLAIMER)}</p></aside>'


def warnings_html(warnings: list[str]) -> str:
    """All API warnings for one estimate in one compact panel."""
    if not warnings:
        return '<div class="ag-panel"><p class="ag-quiet">The API returned no warnings for this estimate.</p></div>'
    items = "".join(f"<li>{esc(w)}</li>" for w in warnings)
    return (f'<section class="ag-panel ag-warnings" aria-label="API warnings">'
            f'<p class="ag-warnings-title">API warnings for this estimate</p><ul>{items}</ul></section>')


def count_tiles_html(counts: dict[str, int]) -> str:
    """Three tiles: engines per review band, number in band colour plus the band name in words."""
    tiles = []
    for band in BAND_ORDER:
        n = int(counts.get(band, 0))
        tiles.append(
            f'<div class="ag-panel ag-tile"><p class="ag-tile-num" style="color: {band_colour(band)}">{n}</p>'
            f'<p class="ag-tile-name"><span class="ag-glyph" aria-hidden="true" style="color: {band_colour(band)}">'
            f'{BAND_GLYPHS[band]}</span>{esc(band_label(band))}</p></div>')
    return f'<div class="ag-tiles">{"".join(tiles)}</div>'


def _fmt_cap(cap: Any) -> str:
    return "None (uncapped)" if cap is None else str(cap)


def spec_plate_html(info: dict) -> str:
    """Model facts as a machined spec plate (label / value cells)."""
    rows = [
        ("Model id", info.get("model_id")),
        ("Model", info.get("model_name")),
        ("Trained", info.get("trained_at")),
        ("Feature version", info.get("feature_version")),
        ("Features", info.get("n_features")),
        ("Remaining-cycle cap", _fmt_cap(info.get("cap"))),
        ("Data", "NASA C-MAPSS FD001, simulated"),
    ]
    cells = "".join(f"<div><dt>{esc(k)}</dt><dd>{esc('not reported' if v is None else v)}</dd></div>"
                    for k, v in rows)
    return f'<dl class="ag-panel ag-plate" aria-label="Model specification">{cells}</dl>'


def footer_html(policy_text: str) -> str:
    return (f'<footer class="ag-footer"><p class="ag-footer-disclaimer">{esc(DISCLAIMER)}</p>'
            f'<p>{esc(policy_text)}</p></footer>')


# ----------------------------------------------------------------------------------- Plotly style
def plotly_layout(height: int) -> dict:
    """Shared dark chart layout (transparent background, quiet grid, Manrope)."""
    axis = dict(gridcolor="rgba(154, 167, 179, .12)", zerolinecolor="rgba(154, 167, 179, .2)",
                linecolor=EDGE, tickfont=dict(color=STEEL, size=13), title_font=dict(color=STEEL, size=14))
    return dict(
        height=height, margin=dict(l=8, r=8, t=28, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_BODY.replace("'", ""), color=STEEL, size=14),
        xaxis=dict(axis), yaxis=dict(axis),
        hoverlabel=dict(bgcolor=ALLOY_TOP, bordercolor=EDGE, font=dict(color=TITANIUM, family="Manrope")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=STEEL, size=13)),
    )


def jitter(unit_id: int, spread: float = 0.28) -> float:
    """Deterministic vertical offset for the fleet strip chart, so markers in one band do not stack."""
    return spread * math.sin(unit_id * 2.399963)  # golden-angle spacing
