```markdown
# Dock Check — Toronto Bike Share Dock Shortage Forecast

A phone-first web app for Bike Share Toronto riders returning a bike. Pick a station and see:

- How many empty docks it has right now.
- The estimated chance of having at least one usable dock at the rider's expected arrival time (12, 24 or 36 minutes).
- A nearby return station with a **Directions** link when the destination is full, closed, stale, or forecast to fill. The app prioritizes low-risk stations within 1 km.

Course: Full Stack Data Science Systems (CRN-18165). Pipeline: notebook → scripts → Flask API → Docker → cloud.

## Data

The project covers **Bike Share Toronto** only — the city's docked bike-share system, run by the Toronto Parking Authority (its live feed is hosted on PBSC Urban Solutions' platform). Dockless services are out of scope because they have no docks to fill.

| Use | Source |
|---|---|
| Training / testing | Max Halford's [`bike-sharing-history`](https://github.com/MaxHalford/bike-sharing-history) archive — Toronto, October 2026 ([Parquet](https://storage.googleapis.com/bike-sharing-history/toronto/bike-share-toronto/2026/Oct.parquet)), snapshots every ~12 min |
| Live predictions | Bike Share Toronto GBFS v3: [`station_status`](https://toronto.publicbikesystem.net/customer/gbfs/v3.0/station_status) + [`station_information`](https://toronto.publicbikesystem.net/customer/gbfs/v3.0/station_information) |

`prepare_data.py` downloads the October file into `data/` (git-ignored) on first run and builds separate labeled datasets for 12, 24 and 36-minute horizons. These targets align with the archive's approximately 12-minute snapshot interval.

## Model and results

- **Prediction horizons:** Three separate models predict whether a station that is currently accepting returns and has at least one empty dock will have zero empty docks in approximately 12, 24 or 36 minutes. The nearest future snapshot is matched within ±3 minutes.
- **Features (per station, per snapshot):** Empty docks, bikes, capacity, empty-dock share, change in empty docks since the previous snapshot (6–18 min earlier), Toronto-local hour and weekday (`zoneinfo("America/Toronto")`, DST-safe), location, neighbourhood fullness within 500 m, and cross-fitted station tendency to fill.
- **Models compared:** The ≤2-dock rule, logistic regression, and gradient-boosted trees. For each horizon, candidate models are evaluated on validation data. Probabilities are calibrated with isotonic regression using validation dates Oct 19–21; alert thresholds are selected on Oct 22–24. The threshold aims for at least 20% precision where validation supports it, otherwise it falls back to the baseline rule's precision. Test dates Oct 25–31 are held out for final evaluation.
- **Selected models:** Gradient-boosted trees were selected for all three horizons using validation performance.
- **Probability display:** The API returns the calibrated model-estimated probability of a shortage and its complement (chance of at least one open dock). The UI displays the open-dock percentage and a plain-language category: likely (≥80%), uncertain (50–79%), or unlikely (<50%). This is an estimate, never a guarantee.

### Held-out test performance

| Metric | 12 minutes | 24 minutes | 36 minutes |
|---|---:|---:|---:|
| Test observations | 850,362 | 849,338 | 848,300 |
| Actual shortage rate | 0.7634% | 1.1262% | 1.3610% |
| Average precision | 24.65% | 26.47% | 27.91% |
| Brier score | 0.006291 | 0.009089 | 0.010935 |
| Brier skill vs. base-rate predictor | 16.97% | 18.37% | 18.54% |
| Precision | 20.10% | 21.19% | 20.21% |
| Recall | 72.15% | 73.58% | 76.30% |

### Probability calibration

Isotonic regression was fitted using validation data from October 19–21. Calibration was evaluated on the held-out October 25–31 test data.

| Calibration metric | 12 minutes | 24 minutes | 36 minutes |
|---|---:|---:|---:|
| Mean predicted shortage risk | 0.8299% | 1.1978% | 1.4577% |
| Actual shortage rate | 0.7634% | 1.1262% | 1.3610% |
| Expected Calibration Error (ECE) | 0.0665% | 0.0779% | 0.1075% |
| Number of non-empty calibration bins | 6 | 5 | 6 |

ECE was calculated using equal-frequency probability bins with duplicate probability boundaries dropped. The number of resulting bins differs across horizons because isotonic regression can produce repeated probability values.

The results show relatively small average calibration errors across the three horizons. Mean predicted shortage risk is slightly higher than the observed shortage rate in each case.

Calibration charts are saved in `artifacts/calibration_charts/`:

- `calibration_12min.png`
- `calibration_24min.png`
- `calibration_36min.png`

The Brier skill scores are positive for all three horizons, indicating improvement over a constant base-rate prediction. Precision and recall describe alert performance at the selected thresholds; they do not measure probability calibration.

### Artifacts

- `artifacts/dock_risk_12.joblib`
- `artifacts/dock_risk_24.joblib`
- `artifacts/dock_risk_36.joblib`
- `artifacts/multi_horizon_metrics.json`
- `artifacts/calibration_charts/`

**Known limitations**

- The rider chooses an approximate arrival time; the model predicts from the current feed snapshot, not the rider's exact route or travel time.
- A displayed probability is an estimate. Even a high percentage cannot guarantee a dock will be free when the rider arrives.
- The data covers October 2026 only. Winter and summer performance may differ.
- A station closed or not accepting returns at the future snapshot is excluded from the training labels.
- Calibration metrics depend on the chosen binning
## Project layout

```text
prepare_data.py          builds labeled datasets
features.py              shared feature calculations
train.py                 trains and evaluates models
predict.py               loads models and generates predictions
calibration_report.py    evaluates calibration and creates charts
app.py                   Flask application
gbfs.py                  live Bike Share Toronto data
templates/               application pages
fixtures/                replay data
tests/                   test suite
artifacts/               trained models and evaluation results
```


## Run it locally

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pytest
.venv/bin/python app.py
```

Open http://127.0.0.1:8080 in your browser.

## Rebuild the data and models

```bash
.venv/bin/python prepare_data.py
.venv/bin/python train.py
.venv/bin/python predict.py
.venv/bin/python calibration_report.py
.venv/bin/python -m pytest -q
```
## Application and API

- `/` — Full-screen map showing station availability and nearby alternatives.
- `/?station=<id>` — Opens a selected station.
- `/station/<id>` — Plain station result page.
- Add `?replay=1` for the historical replay (October 27, 2:13 p.m. Toronto time).
- `GET /api/stations` — Returns station availability, fullness and forecast risk for the map.
- `GET /api/stations/<id>/prediction` — Returns a station prediction as JSON (404 for an unknown station, 503 when fresh live data is unavailable).
- `GET /health` — Checks whether the model is loaded.

**Replay example:** [Station 7002 historical replay](http://127.0.0.1:8080/station/7002?replay=1).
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

The service fetches the feed only when someone opens a page (cached for 60 seconds). The trend feature needs a previous fetch from 6–18 minutes earlier, so after a quiet spell the page says "warming up" and uses a trend of 0.