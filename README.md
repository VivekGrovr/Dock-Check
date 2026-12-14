# Dock Check — Toronto Bike Share dock shortage forecast

A phone-first web app for Bike Share Toronto riders returning a bike. Pick a station and see:

- how many empty docks it has right now,
- whether it is likely to have **zero usable docks about 12 minutes from now**,
- and a nearby return station with a **Directions** link when the destination is full, closed, stale, or forecast to fill. The app prioritizes low-risk stations within 1 km.

Course: Full Stack Data Science Systems (CRN-18165). Pipeline: notebook → scripts → Flask API → Docker → cloud.

## Data

| Use | Source |
|---|---|
| Training / testing | Max Halford's [`bike-sharing-history`](https://github.com/MaxHalford/bike-sharing-history) archive — Toronto, October 2026 ([Parquet](https://storage.googleapis.com/bike-sharing-history/toronto/bike-share-toronto/2026/Oct.parquet)), snapshots every ~12 min |
| Live predictions | Bike Share Toronto GBFS v3: [`station_status`](https://toronto.publicbikesystem.net/customer/gbfs/v3.0/station_status) + [`station_information`](https://toronto.publicbikesystem.net/customer/gbfs/v3.0/station_information) |

`prepare_data.py` downloads the October file into `data/` (git-ignored) on first run.

**Why 12 minutes?** Snapshots arrive every ~12 minutes, so a 12-minute target (window 9-15 min) lines up with the next snapshot and keeps nearly every starting row. Longer horizons that fall between snapshots (for example 30 minutes) keep almost nothing. `prepare_data.py` prints the number of labeled pairs and shortages per split.

## Model and results

- **Label:** station is installed, accepting returns, and has ≥1 empty dock now → 1 if its snapshot nearest 12 min later shows 0 empty docks.
- **Features:** empty docks, bikes, capacity, empty-dock share, change in empty docks since the previous snapshot (6–18 min earlier), Toronto-local hour and weekday (`zoneinfo("America/Toronto")`, DST-safe).
- **Model:** one scikit-learn `Pipeline` — `StandardScaler` + `OneHotEncoder` → `LogisticRegression(class_weight="balanced")`, saved with its threshold as `artifacts/dock_risk.joblib`.
- **Split (UTC dates):** train Oct 1–18, validation Oct 19–24 (threshold chosen here), test Oct 25–31 (scored once).

Test week (Oct 25-31) results for the 12-minute horizon are written to `artifacts/metrics.json` by `train.py` (precision, recall, false and missed alerts per 100 for the rule and the model, plus average precision). Re-run `prepare_data.py` and `train.py` after any change and copy the numbers here; the earlier 24-minute numbers no longer apply.

Shortages are rare, so most alerts are cautious warnings; the score is not a calibrated probability, so the app shows **high / low risk**, not a percentage.

**Known limitations**
- A station that is closed or not accepting returns 12 minutes later is left out of the labels rather than counted as a shortage, so results are slightly optimistic for those cases.
- The archive has no per-station report time, so training could not drop stale readings. Live serving hides the forecast for stations that haven't reported for 30 minutes.

Full walkthrough: [`notebooks/01_data_and_baseline.ipynb`](notebooks/01_data_and_baseline.ipynb).

## Run it locally

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pytest
.venv/bin/python app.py              # use the included model: http://127.0.0.1:8080
```

To rebuild everything from the raw archive:

```bash
.venv/bin/python prepare_data.py     # download October 2026 + build labeled pairs
.venv/bin/python train.py            # train, benchmark, save artifacts/
.venv/bin/python predict.py          # one sample prediction from the saved artifact
.venv/bin/python -m pytest -q        # test suite
```

- `/` station list · `/station/<id>` result page · add `?replay=1` for the labelled historical replay (Oct 27, 2:13 p.m. Toronto time)
- `/map` heat-style map of how packed each station is (share of docks taken), with 12-minute risk dots; `GET /api/stations` returns the data for every station
- `GET /api/stations/<id>/prediction` → JSON (404 unknown station, 503 when fresh live data is unavailable)
- `GET /health` → model loaded

For the recorded St. George example, open [station 7002 in replay](http://127.0.0.1:8080/station/7002?replay=1). The notebook also needs Matplotlib and a Jupyter kernel. Newer offline modeling results are in [the experiments report](experiments/README.md).

## Docker

```bash
docker build -t dock-check .
docker run -p 8080:8080 dock-check
```

The image contains the trained artifact and the replay fixture only — no raw archives. Gunicorn runs one worker so the in-memory snapshot history used for the trend feature is shared.

## Deploy (Google Cloud Run)

```bash
gcloud run deploy dock-check --source . --region northamerica-northeast2 --allow-unauthenticated --min-instances 1
```

The service fetches the feed only when someone opens a page (cached for 60 s). The trend feature needs a previous fetch from 6–18 minutes earlier, so after a quiet spell the page says "warming up" and uses a trend of 0. Re-score the test week with the trend forced to 0 to measure how much that costs at the 12-minute horizon.

## Project layout

```
prepare_data.py   labeled pairs from raw snapshots
features.py       feature calculations shared by training and serving
train.py          pipeline, threshold selection, benchmark, artifact
predict.py        load artifact, score rows
gbfs.py           live GBFS v3 fetch + mapping to training columns
app.py            Flask service (pages + JSON API)
templates/        phone views
fixtures/         replay snapshot
tests/            pytest suite
```
