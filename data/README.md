# Data

Raw files are not committed. Download NASA C-MAPSS from
https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
and place `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` (and other subsets if used) in `data/raw/`.

| Field | Value |
|---|---|
| Source URL | _fill in_ |
| Download date | _fill in_ |
| Archive file name | _fill in_ |
| Terms / licence | check the source page before redistributing |

`python scripts/audit_data.py --subset FD001` writes `data/processed/manifest.json` with each file's SHA-256.
C-MAPSS is a simulated benchmark; results here are not evidence about real aircraft engines.
