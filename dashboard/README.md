# AegisML dashboard

Minimal Streamlit front end for the AegisML inference API. It talks to the API over HTTP only
and never loads the model itself. Research prototype on simulated NASA C-MAPSS data; not for
maintenance decisions.

## Run

Start the API first, then the dashboard (two terminals, from the repo root):

```
pip install -r requirements-api.txt -r requirements-dashboard.txt
uvicorn aegisml.serving.api:app --app-dir src --port 8000
streamlit run dashboard/app.py
```

The API base URL is read from `AEGISML_API_URL` (default `http://localhost:8000`):

```powershell
$env:AEGISML_API_URL = "http://localhost:8000"; streamlit run dashboard/app.py
```

API responses are cached for 60 s; use **Refresh data** in the sidebar to reload.

## What is shown

One column, no sidebar, top to bottom:

- Masthead: the AegisML wordmark, a one-line description and the API status (`/health`) with the
  model id. The disclaimer strip sits directly under it in every page state, including when the API
  is down (then the page shows the start command and a Refresh button instead of data).
- Engine selector (`/engines`) and Refresh.
- Hero: a drawn maintenance-hangar scene with the selected engine's turbofan hanging from a hoist
  (fan, compressor, combustor, turbine, nozzle, with the C-MAPSS sensors located there), next to the
  latest estimated remaining cycles (its stored history sent to `POST /predict/rul`), the review band
  in words and an arc gauge from 0 to 200 cycles. API warnings for that estimate are listed below it.
- Estimated remaining cycles over the engine's cycles (`/engines/{id}/predictions`) with the review
  bands shaded. The open diamond is the label published with the benchmark for the last recorded
  cycle, shown for comparison only.
- Sensor readings over cycles (`/engines/{id}/history`), two per row, default: the first four
  sensors the model uses.
- Fleet: engines per review band, every engine on a 0-200 strip (one marker shape per band), and
  the table (Engine, Review band, Estimated remaining cycles, Cycles, Last cycle), lowest first.
- Optional CSV upload (one engine, `unit_id`, `cycle`, `setting_1..3`, `sensor_1..21`) sent to
  `POST /predict/rul` with "Get estimate".
- Model: a spec plate with the model facts and the serving note exactly as returned by
  `/model/info`, and the validation metrics as reported by the API.

## Look and feel

"Titanium hangar": a dark, brushed-metal interior, like a premium engine display stand under
studio light. Palette, CSS and small HTML builders live in `dashboard/theme.py`; the hero is
`dashboard/engine_hero.py`; fonts and base colours are set in `.streamlit/config.toml`
(Streamlit 1.46+).

- Colour: hangar background `#12171C` with a faint spotlight and brushed texture, alloy panels
  (`#232B33` to `#1A2027`) with a machined top highlight instead of drop shadows, titanium text
  `#E4E8EC`, steel secondary text `#9AA7B3`. Band colours: urgent review `#FF6B5E`, investigate
  `#F4B23E`, monitor `#6CC3E8` (also the focus and interaction accent). All text colours reach at
  least 4.5:1 on the panels (checked in `tests/test_dashboard_theme.py`).
- Type: Saira Semi Condensed for the wordmark, headings and numbers (tabular figures), Manrope for
  body text.
- Motion: one moment. The engine settles on its chains for about two seconds, then separates into
  an exploded view with labels; the Explode / Assemble button repeats it. With reduced motion
  turned on in the operating system, the exploded view is shown directly and nothing moves.
- The hangar drawing is original inline SVG; there are no image files.
- Bands are always named in words (and with a shape), never by colour alone.

## Review bands

Thresholds live in `dashboard/config.yaml` (`dashboard/bands.py` applies them):

| estimated remaining cycles | band |
|---|---|
| <= 30 | urgent review |
| > 30 and <= 75 | investigate |
| > 75 | monitor |

What they mean: a way to sort engines for a human to look at, based on the model's point estimate.

What they do not mean: they are a **prototype policy, not validated maintenance thresholds**. They
were not derived from cost, safety or reliability analysis, the estimate behind them has
substantial error (see `reports/FD001_test_results.md`), and an engine in "monitor" is not shown
to be safe. Do not use them to schedule or defer maintenance.
