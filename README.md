# Dock Check — Toronto Bike Share dock shortage forecast

A phone-first web app for Bike Share Toronto riders returning a bike. Pick a station and see:

- how many empty docks it has right now,
- whether it is likely to have **zero usable docks about 24 minutes from now**,
- and a nearby return station with a **Directions** link when the destination is full, closed, stale, or forecast to fill. The app prioritizes low-risk stations within 1 km.

Course: Full Stack Data Science Systems (CRN-18165). Pipeline: notebook → scripts → Flask API → Docker → cloud.

## Data

The project covers **Bike Share Toronto** only — the city's docked bike-share system, run by the Toronto Parking Authority (its live feed is hosted on PBSC Urban Solutions' platform). Dockless services are out of scope because they have no docks to fill.

| Use | Source |
|---|---|
| Training / testing | Max Halford's [`bike-sharing-history`](https://github.com/MaxHalford/bike-sharing-history) archive — Toronto, October 2026 ([Parquet](https://storage.googleapis.com/bike-sharing-history/toronto/bike-share-toronto/2026/Oct.parquet)), snapshots every ~12 min |
| Live predictions | Bike Share Toronto GBFS v3: [`station_status`](https://toronto.publicbikesystem.net/customer/gbfs/v3.0/station_status) + [`station_information`](https://toronto.publicbikesystem.net/customer/gbfs/v3.0/station_information) |

`prepare_data.py` downloads the October file into `data/` (git-ignored) on first run.

**Why 24 minutes, not 30?** Snapshots arrive every 12 minutes. A 24-minute target (window 21–27 min) keeps 3,734,849 labeled pairs; a 30-minute target (27–33 min) falls between snapshots and keeps only 1,019.

## Model and results

- **Label:** station is installed, accepting returns, and has ≥1 empty dock now → 1 if its snapshot nearest 24 min later shows 0 empty docks.
- **Features (per station, per snapshot):** empty docks, bikes, capacity, empty-dock share, change in empty docks since the previous snapshot (6–18 min earlier), Toronto-local hour and weekday (`zoneinfo("America/Toronto")`, DST-safe), location, **how packed the stations within 500 m are right now** (mean share of docks taken, number that are full), and a **learned per-station tendency to fill** (`TargetEncoder`, cross-fitted so a row never sees its own label).
- **Models compared:** the rule (warn at ≤ 2 empty docks), logistic regression on the station's own counts and time, and gradient-boosted trees (`HistGradientBoostingClassifier`, balanced class weights) on all features. Each model's alert threshold is the one with the highest recall whose precision is at least the rule's; the model with the best validation recall is saved with its threshold as `artifacts/dock_risk.joblib`. **Boosted trees won.**
- **Split (UTC dates):** train Oct 1–18, validation Oct 19–24 (model and threshold chosen here), test Oct 25–31 (scored once).

Test week (849,338 observations, 9,565 shortages, base rate 1.13%):

| | Recall (shortages caught) | Precision | Missed shortages | False alerts / 100 | Average precision |
|---|---|---|---|---|---|
| Rule: ≤ 2 empty docks | 0.808 | 0.103 | 1,837 | 7.97 | 0.118 |
| Logistic regression | 0.842 | 0.103 | 1,510 | 8.26 | 0.145 |
| **Boosted trees (used by the app)** | **0.946** | **0.106** | **519** | 8.98 | **0.277** |

The boosted model misses about a third as many shortages as logistic regression at the same precision. A feature-removal check on the validation week shows trees alone (same basic inputs) already lift recall from 0.84 to 0.91; location, neighbourhood and station tendency add the rest. It also trades off better: on validation it keeps 77% recall at 20% precision (logistic: about 20%). Shortages are rare, so most alerts are cautious warnings; the score is not a calibrated probability, so the app shows **high / low risk**, not a percentage.

**Known limitations**
- The forecast is for the station about 24 minutes ahead, not for a specific rider: the app doesn't know the rider's route or arrival time.
- A station that is closed or not accepting returns 24 minutes later is left out of the labels rather than counted as a shortage, so results are slightly optimistic for those cases.
- The archive has no per-station report time, so training could not drop stale readings. Live serving hides the forecast for stations that haven't reported for 30 minutes.

Walkthroughs: [`notebooks/01_data_and_baseline.ipynb`](notebooks/01_data_and_baseline.ipynb) (data, labels, baseline) and [`notebooks/02_model_comparison.ipynb`](notebooks/02_model_comparison.ipynb) (rule vs logistic vs boosted trees, feature importance).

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

- `/` full-screen heat map of how packed stations are, with a glass search box; pick a station to see its data table and a pin with nearby alternatives (`/?station=<id>` links straight to one) · `/station/<id>` plain result page · add `?replay=1` for the labelled historical replay (Oct 27, 2:13 p.m. Toronto time)
- `GET /api/stations` returns every station's free docks, fullness (share of docks taken) and 24-minute risk, used by the map
- `GET /api/stations/<id>/prediction` → JSON (404 unknown station, 503 when fresh live data is unavailable)
- `GET /health` → model loaded

Select **How it works** on the map or [open the interactive replay](http://127.0.0.1:8080/?replay=1&station=7002). At 2:13 p.m. the replay pauses. Stay at St. George or tap **Go** beside Huron to compare the outcome at 2:38 p.m. Tap any time to revisit an observation. The back arrow returns to historical search, where **go live** opens the current map.

The four October 27 observations in `fixtures/replay-counts.json` include the archive commit for each reading. The model uses only the 2:01 and 2:13 p.m. data from the original replay fixture. The 2:26 and 2:38 p.m. observations show what happened afterward. The last reading was 25 minutes after the prediction, the closest archived observation to the 24-minute forecast.

The notebook also needs Matplotlib and a Jupyter kernel. Newer offline modeling results are in [the experiments report](experiments/README.md).

## Docker

```bash
docker build -t dock-check .
docker run -p 8080:8080 dock-check
```

The image contains the trained artifact and the replay fixture only — no raw archives. Gunicorn runs one worker so the in-memory snapshot history used for the trend feature is shared.

## Android app (APK)

`android/` is a thin Android client: a WebView that opens the Dock Check server full screen, asks for location permission, opens Directions in Google Maps, and shows a "can't reach Dock Check" screen when offline. The model still runs on the server. The app needs no Android Studio; the Gradle wrapper downloads what it needs. You need JDK 17+ and the Android SDK (API 34).

```bash
.venv/bin/gunicorn --bind 0.0.0.0:8080 --workers 1 --threads 4 "app:create_app()"   # server reachable on your Wi-Fi
cd android && ./gradlew assembleDebug                                                 # app/build/outputs/apk/debug/app-debug.apk
```

The server address is `dockCheckUrl` in `android/gradle.properties`. The default is a Wi-Fi test address (the phone must be on the same network; "Stations near me" needs HTTPS, so it won't work there). After deploying, set it to the public `https://` URL and rebuild. Plain `http` is then switched off automatically.

## Deploy (Google Cloud Run)

```bash
gcloud run deploy dock-check --source . --region northamerica-northeast2 --allow-unauthenticated --min-instances 1
```

The service fetches the feed only when someone opens a page (cached for 60 s). The trend feature needs a previous fetch from 6–18 minutes earlier, so after a quiet spell the page says "warming up" and uses a trend of 0. That costs very little: re-scoring the test week with the trend forced to 0 gives recall 0.841 vs 0.842.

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
