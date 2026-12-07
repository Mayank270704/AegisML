"""Pure-function tests for the dashboard theme and the engine hero (no server, no Streamlit runtime)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.engine_hero import PARTS, engine_hero_html, gauge_angle  # noqa: E402
from dashboard.theme import (  # noqa: E402
    ALLOY_BOTTOM, ALLOY_TOP, BAND_COLOURS, DISCLAIMER, HANGAR, STEEL, TITANIUM, band_policy_text, contrast_ratio,
    count_tiles_html, footer_html, masthead_html, plotly_layout, spec_plate_html, warnings_html,
)

POLICY = band_policy_text(30, 75)
EVIL = '<script>alert("x")</script>'
BANNED = ("will fail", "guarantee", "safe to", "failure date")


def _hero(label="Engine 7", rul=42.0, band="investigate", policy=POLICY):
    return engine_hero_html(label, rul, band, policy)


def _all_generated_html() -> list[str]:
    info = {"model_id": "FD001_lightgbm_none_cv", "model_name": "lightgbm", "cap": None,
            "trained_at": "2026-12-07T09:25:14+00:00", "feature_version": "v1", "n_features": 197}
    return [
        masthead_html(True, "FD001_lightgbm_none_cv"), masthead_html(False), footer_html(POLICY),
        warnings_html(["short history: 10 cycles < 20 (rolling features partly undefined)"]), warnings_html([]),
        count_tiles_html({"urgent review": 3, "investigate": 4, "monitor": 5}), spec_plate_html(info),
        *(_hero(band=b) for b in BAND_COLOURS),
    ]


def test_disclaimer_text_is_exact_and_in_both_masthead_states():
    assert DISCLAIMER == "Research prototype on simulated C-MAPSS data. Not for maintenance decisions."
    online, down = masthead_html(True, "m1"), masthead_html(False)
    assert DISCLAIMER in online and DISCLAIMER in down
    assert "API online, model loaded" in online and "API not reachable" in down
    assert DISCLAIMER in footer_html(POLICY)


def test_hero_has_parts_band_words_accessibility_and_motion_controls():
    page = _hero()
    for _, name, _, _, _ in PARTS:
        assert f">{name}<" in page
    assert {"Fan", "Compressor", "Combustor", "Turbine", "Nozzle"} == {name for _, name, _, _, _ in PARTS}
    assert ">Investigate<" in page  # band in words, not only colour
    assert 'aria-label="' in page and 'role="img"' in page
    assert "@media (prefers-reduced-motion: reduce)" in page
    assert "<button" in page and 'aria-pressed="false"' in page
    assert "estimated remaining cycles" in page and POLICY in page


def test_hero_contains_hangar_scene_and_hoist():
    page = _hero()
    assert 'id="hangar"' in page and 'id="hoist"' in page
    assert "<img" not in page and "url(http" not in page  # inline drawing only, no external images


@pytest.mark.parametrize("rul, angle", [(-25, 0.0), (0, 0.0), (100, 90.0), (200, 180.0), (450, 180.0),
                                        (float("nan"), 0.0)])
def test_gauge_angle_is_clamped(rul, angle):
    assert gauge_angle(rul) == pytest.approx(angle)


def test_needle_angle_in_hero_is_clamped():
    assert 'data-angle="180.00"' in _hero(rul=999)
    assert 'data-angle="0.00"' in _hero(rul=-5)


def test_user_supplied_strings_are_escaped():
    escaped = "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"
    page = _hero(label=EVIL, policy=EVIL)
    assert 'alert("x")' not in page and escaped in page
    for markup in (masthead_html(True, EVIL), warnings_html([EVIL]), footer_html(EVIL),
                   spec_plate_html({"model_id": EVIL, "model_name": EVIL})):
        assert "<script>" not in markup and escaped in markup


def test_no_certainty_wording_in_generated_html():
    for markup in _all_generated_html():
        low = markup.lower()
        assert not [p for p in BANNED if p in low]


def test_band_policy_label_and_band_names():
    assert "prototype policy, not validated maintenance thresholds" in POLICY
    tiles = count_tiles_html({"urgent review": 1})
    assert "Urgent review" in tiles and "Investigate" in tiles and "Monitor" in tiles


def test_palette_contrast_on_panels():
    for bg in (ALLOY_TOP, ALLOY_BOTTOM, HANGAR):
        assert contrast_ratio(TITANIUM, bg) >= 4.5
        assert contrast_ratio(STEEL, bg) >= 4.5
        for colour in BAND_COLOURS.values():
            assert contrast_ratio(colour, bg) >= 4.5


def test_plotly_layout_is_dark_and_transparent():
    layout = plotly_layout(300)
    assert layout["height"] == 300
    assert layout["paper_bgcolor"] == layout["plot_bgcolor"] == "rgba(0,0,0,0)"
