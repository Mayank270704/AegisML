"""Hero for the dashboard: a turbofan hanging from a hoist in a maintenance hangar, which settles on
its chains and then splits into an exploded view, next to a metallic estimate panel with an arc gauge.

`engine_hero_html` returns a complete small HTML document (inline SVG + CSS + a few lines of vanilla JS)
for `streamlit.components.v1.html`. Original drawing, no external images. Pure functions, no Streamlit.
"""
from __future__ import annotations

import math

from .theme import (
    BAND_COLOURS, BAND_GLYPHS, EDGE, GAUGE_MAX, GOOGLE_FONTS_URL, STEEL, TITANIUM, band_colour, band_label,
    css_variables, esc,
)

# (id, label, C-MAPSS sensors located there, horizontal offset in the exploded view, label x when assembled)
PARTS = (
    ("fan", "Fan", "Nf (fan speed)", -70, 284),
    ("compressor", "Compressor", "T24, T30, P30", -30, 394),
    ("combustor", "Combustor", "Nc (core speed)", 0, 486),
    ("turbine", "Turbine", "T50", 30, 563),
    ("nozzle", "Nozzle", "", 70, 650),
)
FLOOR_Y = 300


def gauge_angle(rul: float, max_cycles: float = GAUGE_MAX) -> float:
    """Needle rotation in degrees: 0 points at 0 cycles (left), 180 at `max_cycles` (right). Clamped."""
    try:
        value = float(rul)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(value):
        return 0.0
    return min(max(value, 0.0), float(max_cycles)) / float(max_cycles) * 180.0


# ------------------------------------------------------------------------------------- the scene
def _defs() -> str:
    return f"""<defs>
  <linearGradient id="metal" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#B9C2CA"/><stop offset=".12" stop-color="#F1F4F6"/>
    <stop offset=".22" stop-color="#C3CBD2"/><stop offset=".55" stop-color="#7D8994"/>
    <stop offset="1" stop-color="#3C4650"/></linearGradient>
  <linearGradient id="metalDark" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#8E99A3"/><stop offset=".2" stop-color="#C9D0D6"/>
    <stop offset="1" stop-color="#36404A"/></linearGradient>
  <radialGradient id="glow" cx=".5" cy=".5" r=".5">
    <stop offset="0" stop-color="#FFB072" stop-opacity=".42"/><stop offset="1" stop-color="#FF7A3C" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="wall" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#0F1418"/><stop offset=".35" stop-color="#171D23"/>
    <stop offset="1" stop-color="#12171C"/></linearGradient>
  <linearGradient id="apron" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#25303A"/><stop offset=".62" stop-color="#1E2830"/>
    <stop offset=".64" stop-color="#1A2229"/><stop offset="1" stop-color="#161D23"/></linearGradient>
  <linearGradient id="floor" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#1C232A"/><stop offset="1" stop-color="#0F1418"/></linearGradient>
  <linearGradient id="cone" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#FFFFFF" stop-opacity=".07"/><stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/>
  </linearGradient>
  <radialGradient id="spot" cx=".5" cy=".5" r=".5">
    <stop offset="0" stop-color="#FFFFFF" stop-opacity=".06"/><stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/>
  </radialGradient>
  <pattern id="hazard" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
    <rect width="14" height="14" fill="#14191E"/><rect width="7" height="14" fill="#C9A227"/></pattern>
  <linearGradient id="fadeGrad" gradientUnits="userSpaceOnUse" x1="0" y1="{FLOOR_Y}" x2="0" y2="420">
    <stop offset="0" stop-color="#FFFFFF"/><stop offset="1" stop-color="#000000"/></linearGradient>
  <mask id="fade" maskUnits="userSpaceOnUse" x="0" y="-50" width="900" height="470">
    <rect x="0" y="{FLOOR_Y}" width="900" height="120" fill="url(#fadeGrad)"/></mask>
</defs>"""


def _roof_y(x: float, y_end: float, y_mid: float) -> float:
    """y of the quadratic roof curve M0,y_end Q450,y_mid 900,y_end at horizontal position x."""
    t = x / 900.0
    return (1 - t) ** 2 * y_end + 2 * (1 - t) * t * y_mid + t ** 2 * y_end


def _hangar() -> str:
    webs = []
    for i, x in enumerate(range(30, 900, 60)):
        x2 = x + 30
        a, b = (x, _roof_y(x, 64, -36)), (x2, _roof_y(x2, 92, -6))
        if i % 2:
            a, b = (x, _roof_y(x, 92, -6)), (x2, _roof_y(x2, 64, -36))
        webs.append(f'<line x1="{a[0]}" y1="{a[1]:.1f}" x2="{b[0]}" y2="{b[1]:.1f}"/>')
    lights = []
    for x in (150, 330, 570, 750):
        lights.append(f'<polygon points="{x - 14},62 {x + 14},62 {x + 95},{FLOOR_Y} {x - 95},{FLOOR_Y}" '
                      f'fill="url(#cone)"/><rect x="{x - 16}" y="56" width="32" height="5" rx="2" fill="#3A4651"/>'
                      f'<rect x="{x - 12}" y="61" width="24" height="2" fill="#C9D3DB" opacity=".55"/>')
    floor_lines = "".join(
        f'<line x1="{450 + k * 110}" y1="{FLOOR_Y}" x2="{450 + k * 330}" y2="420"/>' for k in range(-4, 5))
    ribs_left = "".join(f'<line x1="{x}" y1="132" x2="{x}" y2="{FLOOR_Y}"/>' for x in range(236, 300, 12))
    ribs_right = "".join(f'<line x1="{x}" y1="132" x2="{x}" y2="{FLOOR_Y}"/>' for x in range(612, 676, 12))
    return f"""<g id="hangar" aria-hidden="true">
  <rect y="-50" width="900" height="{FLOOR_Y + 50}" fill="url(#wall)"/>
  <rect x="300" y="132" width="300" height="{FLOOR_Y - 132}" fill="url(#apron)"/>
  <line x1="300" y1="243" x2="600" y2="243" stroke="#2C3741" stroke-width="1"/>
  <g fill="#161C22" stroke="#1F272E" stroke-width="1">
    <rect x="230" y="132" width="70" height="{FLOOR_Y - 132}"/>
    <rect x="600" y="132" width="76" height="{FLOOR_Y - 132}"/>
  </g>
  <g stroke="#1F272E">{ribs_left}{ribs_right}</g>
  <rect x="226" y="126" width="454" height="6" fill="#1C232A"/>
  <path d="M900 158 L846 158 L796 70 L820 70 L874 140 L900 140 Z" fill="#192027"/>
  <g fill="none" stroke="#28313A" stroke-width="1.2">
    <path d="M0 64 Q450 -36 900 64"/><path d="M0 92 Q450 -6 900 92"/>{''.join(webs)}</g>
  {''.join(lights)}
  <ellipse cx="450" cy="170" rx="300" ry="150" fill="url(#spot)"/>
  <rect y="{FLOOR_Y}" width="900" height="120" fill="url(#floor)"/>
  <g stroke="#1F272F" stroke-width="1">{floor_lines}</g>
  <rect x="120" y="314" width="660" height="5" fill="url(#hazard)" opacity=".5"/>
  <rect x="40" y="350" width="820" height="6" fill="url(#hazard)" opacity=".45"/>
</g>"""


def _stage_lines(x0: int, x1: int, y0: int, y1: int, step: int = 8) -> str:
    return "".join(f'<line x1="{x}" y1="{y0 + 3}" x2="{x}" y2="{y1 - 3}"/>' for x in range(x0 + step, x1, step))


def _parts() -> dict[str, str]:
    blades = "".join(f'<path d="M241 {y} Q252 {y - 4} 263 {y}"/>' for y in range(122, 216, 11))
    return {
        "fan": f"""
    <path d="M336 96 L276 99 C250 101 236 120 234 168 C236 216 250 235 276 237 L336 240 Z"
          fill="url(#metal)" stroke="{EDGE}"/>
    <ellipse cx="252" cy="168" rx="13" ry="58" fill="#0E1216" stroke="#2E3842"/>
    <g fill="none" stroke="#5C6873" stroke-width="1">{blades}</g>
    <path d="M253 151 C239 157 237 179 253 185 Z" fill="url(#metalDark)"/>
    <path d="M280 100 L334 98" stroke="#FFFFFF" stroke-opacity=".35" stroke-width="1.5"/>""",
        "compressor": f"""
    <g fill="url(#metal)" stroke="{EDGE}">
      <rect x="336" y="106" width="40" height="124" rx="3"/><rect x="376" y="114" width="38" height="108" rx="3"/>
      <rect x="414" y="122" width="38" height="92" rx="3"/></g>
    <g stroke="#000000" stroke-opacity=".22">{_stage_lines(336, 376, 106, 230)}{_stage_lines(376, 414, 114, 222)}
      {_stage_lines(414, 452, 122, 214)}</g>""",
        "combustor": f"""
    <rect x="452" y="120" width="68" height="96" rx="6" fill="url(#metal)" stroke="{EDGE}"/>
    <ellipse cx="486" cy="168" rx="30" ry="34" fill="url(#glow)"/>
    <g fill="#4A555F">{''.join(f'<circle cx="{x}" cy="128" r="2.2"/>' for x in (464, 478, 492, 506))}</g>""",
        "turbine": f"""
    <g fill="url(#metal)" stroke="{EDGE}">
      <rect x="520" y="124" width="26" height="88" rx="3"/><rect x="546" y="118" width="30" height="100" rx="3"/>
      <rect x="576" y="112" width="30" height="112" rx="3"/></g>
    <g stroke="#000000" stroke-opacity=".22">{_stage_lines(520, 546, 124, 212, 7)}{_stage_lines(546, 576, 118, 218, 7)}
      {_stage_lines(576, 606, 112, 224, 7)}</g>""",
        "nozzle": f"""
    <path d="M606 114 L676 132 L676 204 L606 222 Z" fill="url(#metal)" stroke="{EDGE}"/>
    <path d="M606 146 L702 168 L606 190 Z" fill="url(#metalDark)" stroke="{EDGE}"/>""",
    }


_TRANSITION = "transition: transform 1.2s cubic-bezier(.16, 1, .3, 1)"


def _engine_and_labels() -> tuple[str, str]:
    shapes = _parts()
    groups, labels = [], []
    for pid, name, sensors, offset, lx in PARTS:
        groups.append(f'<g id="part-{pid}" class="part" data-offset="{offset}" '
                      f'style="transform: translateX(0px); {_TRANSITION}">{shapes[pid]}</g>')
        sensor_text = (f'<text x="{lx}" y="282" text-anchor="middle" class="sensors">{esc(sensors)}</text>'
                       if sensors else "")
        labels.append(
            f'<g class="label" data-offset="{offset}" style="transform: translateX(0px)">'
            f'<line x1="{lx}" y1="242" x2="{lx}" y2="252" stroke="{STEEL}" stroke-width="1"/>'
            f'<text x="{lx}" y="267" text-anchor="middle" class="part-name">{esc(name)}</text>{sensor_text}</g>')
    return f'<g id="engine">{"".join(groups)}</g>', f'<g id="labels">{"".join(labels)}</g>'


def _hoist() -> str:
    return f"""<g id="hoist" aria-hidden="true">
  <line x1="200" y1="-50" x2="200" y2="16" stroke="#2A333C" stroke-width="3"/>
  <line x1="700" y1="-50" x2="700" y2="16" stroke="#2A333C" stroke-width="3"/>
  <rect x="120" y="16" width="660" height="7" rx="2" fill="#2A333C" stroke="#36414B"/>
  <rect x="418" y="23" width="64" height="15" rx="3" fill="url(#metalDark)" stroke="{EDGE}"/>
  <circle cx="434" cy="24" r="4" fill="#1A2027"/><circle cx="466" cy="24" r="4" fill="#1A2027"/>
</g>"""


def _suspension() -> str:
    return """<g id="suspension" aria-hidden="true">
  <g stroke="#7C8893" stroke-width="3" stroke-dasharray="4 3" fill="none">
    <line x1="436" y1="38" x2="372" y2="80"/><line x1="464" y1="38" x2="528" y2="80"/></g>
  <rect x="352" y="80" width="196" height="6" rx="2" fill="url(#metalDark)" stroke="#2E3842"/>
  <g stroke="#C9A227" stroke-opacity=".8" stroke-width="3">
    <line x1="362" y1="86" x2="362" y2="107"/><line x1="538" y1="86" x2="538" y2="119"/></g>
</g>"""


def _stand() -> str:
    return f"""<g id="stand" aria-hidden="true">
  <rect x="330" y="{FLOOR_Y - 6}" width="260" height="6" rx="2" fill="#2A333C" stroke="#36414B"/>
  <g fill="#2A333C" stroke="#36414B">
    <path d="M372 {FLOOR_Y - 6} L380 {FLOOR_Y - 20} L414 {FLOOR_Y - 20} L422 {FLOOR_Y - 6} Z"/>
    <path d="M498 {FLOOR_Y - 6} L506 {FLOOR_Y - 20} L540 {FLOOR_Y - 20} L548 {FLOOR_Y - 6} Z"/></g>
  <g fill="#1A2027" stroke="#36414B">
    <circle cx="344" cy="{FLOOR_Y + 2}" r="5"/><circle cx="576" cy="{FLOOR_Y + 2}" r="5"/></g>
</g>"""


def scene_svg() -> str:
    engine, labels = _engine_and_labels()
    return f"""<svg class="scene" viewBox="0 -50 900 470" preserveAspectRatio="xMidYMid meet" role="img"
  aria-label="Drawing of a maintenance hangar: a turbofan engine hangs from an overhead hoist above an engine stand
 and separates into five parts, fan, compressor, combustor, turbine and nozzle.">
{_defs()}
{_hangar()}
<g opacity=".1" mask="url(#fade)"><use href="#engine" transform="matrix(1 0 0 -0.45 0 435)"/></g>
{_stand()}
{_hoist()}
<g id="suspended">{_suspension()}{engine}{labels}</g>
</svg>"""


# ------------------------------------------------------------------------------------- the gauge
def _arc_point(v: float, r: float, cx: float = 100, cy: float = 100) -> tuple[float, float]:
    theta = math.pi - v / GAUGE_MAX * math.pi
    return cx + r * math.cos(theta), cy - r * math.sin(theta)


def _arc(v0: float, v1: float, r: float = 80) -> str:
    (x0, y0), (x1, y1) = _arc_point(v0, r), _arc_point(v1, r)
    return f"M{x0:.2f} {y0:.2f} A{r} {r} 0 0 1 {x1:.2f} {y1:.2f}"


def gauge_svg(rul: float, band: str, urgent: float = 30, investigate: float = 75) -> str:
    segments = ((0, urgent, "urgent review"), (urgent, investigate, "investigate"), (investigate, GAUGE_MAX, "monitor"))
    arcs = "".join(f'<path d="{_arc(min(a, GAUGE_MAX), min(b, GAUGE_MAX))}" stroke="{BAND_COLOURS[name]}" '
                   f'stroke-width="10" fill="none"/>' for a, b, name in segments)
    ticks = []
    for v in (0, urgent, investigate, GAUGE_MAX):
        (x, y) = _arc_point(v, 98)
        anchor = "end" if v < GAUGE_MAX * 0.3 else ("start" if v > GAUGE_MAX * 0.7 else "middle")
        ticks.append(f'<text x="{x:.1f}" y="{min(y, 112):.1f}" text-anchor="{anchor}">{v:g}</text>')
    shown = esc(f"{float(rul):.0f}")
    return f"""<svg class="gauge" viewBox="0 0 200 118" role="img"
  aria-label="Gauge from 0 to {GAUGE_MAX} estimated remaining cycles: needle at {shown}, band {esc(band_label(band))}">
  <path d="{_arc(0, GAUGE_MAX)}" stroke="#2E3842" stroke-width="12" fill="none"/>
  {arcs}
  <g class="ticks">{''.join(ticks)}</g>
  <g class="needle" data-angle="{gauge_angle(rul):.2f}" style="transform: rotate(0deg)">
    <line x1="100" y1="100" x2="30" y2="100" stroke="{TITANIUM}" stroke-width="3" stroke-linecap="round"/>
  </g>
  <circle cx="100" cy="100" r="7" fill="#C9D0D6" stroke="#2E3842" stroke-width="2"/>
</svg>"""


# -------------------------------------------------------------------------------------- document
def _css() -> str:
    return f""":root {{{css_variables()}
}}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; background: transparent; color: var(--titanium); font-family: var(--font-body); }}
.hero {{ display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(300px, 1fr); gap: 16px; height: 432px; }}
.panel {{ background: var(--alloy); border: 1px solid var(--edge); box-shadow: var(--machined); border-radius: 14px; }}
.stage {{ position: relative; overflow: hidden; background: #0F1418; }}
.scene {{ display: block; width: 100%; height: 100%; }}
.part-name {{ font: 600 16px var(--font-body); fill: var(--titanium); }}
.sensors {{ font: 500 13px var(--font-body); fill: var(--steel); }}
.label {{ opacity: 0; transition: transform 1.2s cubic-bezier(.16, 1, .3, 1), opacity .25s ease; }}
.is-exploded .label {{ opacity: 1; transition: transform 1.2s cubic-bezier(.16, 1, .3, 1), opacity .6s ease .6s; }}
@keyframes sway {{ 0%, 100% {{ transform: translateY(0); }} 50% {{ transform: translateY(2px); }} }}
.sway {{ animation: sway 1s ease-in-out 2; }}
.toggle {{ position: absolute; left: 14px; bottom: 14px; min-height: 44px; min-width: 44px; padding: 6px 16px;
  font: 600 14px var(--font-body); color: var(--titanium); cursor: pointer; border-radius: 8px;
  background: linear-gradient(180deg, #2B3540, #1F262E); border: 1px solid #3A4651; box-shadow: var(--machined); }}
.toggle:hover {{ border-color: var(--accent); }}
.toggle:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
.estimate {{ padding: 16px 22px; display: flex; flex-direction: column; justify-content: center; }}
.estimate p {{ margin: 0; }}
.engine {{ font: 600 20px var(--font-display); color: var(--titanium); }}
.num {{ font: 600 88px/1 var(--font-display); font-variant-numeric: tabular-nums; color: var(--titanium);
  margin: 6px 0 2px !important; letter-spacing: -.01em; }}
.unit {{ font-size: 16px; color: var(--steel); }}
.band {{ margin-top: 10px !important; font-weight: 600; font-size: 16px; color: var(--band); }}
.band .glyph {{ display: inline-block; width: 1.2em; }}
.gauge {{ width: calc(100% - 28px); max-width: 190px; margin: 6px 14px 4px; overflow: visible; }}
.gauge .ticks text {{ font: 500 13px var(--font-body); fill: var(--steel); }}
.needle {{ transform-box: view-box; transform-origin: 100px 100px;
  transition: transform 1s cubic-bezier(.16, 1, .3, 1); }}
.policy {{ font-size: 14px; line-height: 1.45; color: var(--steel); }}
@media (min-width: 641px) and (max-width: 900px) {{
  .num {{ font-size: 64px; }}
  .gauge {{ max-width: 150px; }}
}}
@media (max-width: 640px) {{
  .hero {{ grid-template-columns: minmax(0, 1fr); grid-template-rows: auto auto; height: auto; gap: 10px; }}
  .stage {{ aspect-ratio: 900 / 470; }}
  .toggle {{ left: 8px; bottom: 8px; padding: 4px 12px; font-size: 14px; }}
  .part-name {{ font-size: 20px; }}
  .sensors {{ display: none; }}
  .estimate {{ display: grid; grid-template-columns: minmax(0, 1fr) 112px; column-gap: 10px; padding: 10px 14px; }}
  .estimate .engine, .estimate .num, .estimate .unit, .estimate .band {{ grid-column: 1; }}
  .engine {{ font-size: 16px; }}
  .num {{ font-size: 48px; margin: 2px 0 0 !important; }}
  .unit {{ font-size: 14px; }}
  .band {{ margin-top: 4px !important; font-size: 14px; }}
  .gauge {{ grid-column: 2; grid-row: 1 / span 4; align-self: center; width: 100%; margin: 0; }}
  .policy {{ grid-column: 1 / -1; margin-top: 6px !important; font-size: 12px; line-height: 1.35; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .sway {{ animation: none !important; }}
  .part, .label, .needle, .is-exploded .label {{ transition: none !important; }}
}}"""


_SCRIPT = """
(function () {
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var root = document.getElementById('hero');
  var moving = Array.prototype.slice.call(document.querySelectorAll('[data-offset]'));
  var btn = document.getElementById('toggle');
  var needle = document.querySelector('.needle');
  function setExploded(on, animate) {
    moving.forEach(function (el) {
      if (!animate) { el.style.transition = 'none'; }
      el.style.transform = 'translateX(' + (on ? el.getAttribute('data-offset') : 0) + 'px)';
    });
    root.classList.toggle('is-exploded', on);
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
    btn.textContent = on ? 'Assemble' : 'Explode';
  }
  function showNeedle() { needle.style.transform = 'rotate(' + needle.getAttribute('data-angle') + 'deg)'; }
  var timer = null;
  btn.addEventListener('click', function () {
    if (timer) { clearTimeout(timer); timer = null; }
    setExploded(btn.getAttribute('aria-pressed') !== 'true', !reduce);
  });
  if (reduce) { setExploded(true, false); needle.style.transition = 'none'; showNeedle(); return; }
  document.getElementById('suspended').classList.add('sway');
  setTimeout(showNeedle, 300);
  timer = setTimeout(function () { timer = null; setExploded(true, true); }, 2100);
})();
"""


def engine_hero_html(engine_label: str, rul: float, band: str, policy_text: str,
                     urgent: float = 30, investigate: float = 75) -> str:
    """Complete HTML document for the hero: hangar scene with the exploding engine, plus the estimate panel."""
    colour = band_colour(band)
    glyph = BAND_GLYPHS.get(band, "")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="{GOOGLE_FONTS_URL}" rel="stylesheet">
<style>{_css()}</style></head>
<body>
<div class="hero" id="hero">
  <div class="panel stage">
    {scene_svg()}
    <button id="toggle" class="toggle" type="button" aria-pressed="false" aria-label="Exploded view">Explode</button>
  </div>
  <section class="panel estimate" aria-label="Estimate for {esc(engine_label)}">
    <p class="engine">{esc(engine_label)}</p>
    <p class="num">{esc(f"{float(rul):.0f}")}</p>
    <p class="unit">estimated remaining cycles</p>
    <p class="band"
       style="--band: {colour}"><span class="glyph" aria-hidden="true">{glyph}</span>{esc(band_label(band))}</p>
    {gauge_svg(rul, band, urgent, investigate)}
    <p class="policy">{esc(policy_text)}</p>
  </section>
</div>
<script>{_SCRIPT}</script>
</body></html>"""
