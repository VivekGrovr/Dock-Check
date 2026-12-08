# Dock Check — project review for the team

*Status as of December 7, 2026. Repo: `VivekGrovr/toronto-bike-dock-forecast` (private).*

## 1. What we built, in one paragraph

**Dock Check** is a phone-first web app for **Bike Share Toronto** riders (the city's docked system, run by the Toronto Parking Authority). A rider picks the station where they plan to return their bike. The app shows how many empty docks it has now and whether it is likely to have **zero empty docks about 24 minutes later**. If the station is full, closed, or high risk, the app recommends the nearest low-risk station within 1 km with a Directions link. A full-screen heat map shows which areas of the city are packed right now.

## 2. Where everything stands

| Part | Status |
|---|---|
| Data pipeline (real Toronto data, labels) | Done |
| Baseline model + benchmark vs a simple rule | Done |
| Notebook → scripts (`prepare_data.py`, `train.py`, `predict.py`) | Done |
| Flask app: heat map home screen, station results, JSON API | Done, works on live data |
| Automated tests | 33 tests, all passing |
| ML Canvas (Google Doc + `docs/ml-canvas.md`) | Done, updated for the professor's feedback |
| Dockerfile + pinned requirements | Written, **not yet built** (Docker isn't installed on Vivek's Mac) |
| Public cloud URL | **Not done**. Needs a Google Cloud project with billing |
| GitHub team workflow (each person's branches and pull requests) | **Not done**. Repo exists; all commits are on `main` so far |

## 3. How we did it

### Step 1 — Checked that real data exists before committing to the idea
The professor said to verify first that we could get **historical snapshots of empty-dock counts**. We found Max Halford's `bike-sharing-history` archive, which records Toronto's public GBFS feed every ~12 minutes since April 2024, packaged as monthly Parquet files (~100 MB total). We downloaded samples and confirmed it has exactly the fields we need: `num_docks_available`, `num_bikes_available`, `capacity`, latitude/longitude, and timestamp. We compared it with another archive (`siefkenj/toronto-bikeshare-data`) and kept Max Halford's because it is cleaner and includes capacity and location.

### Step 2 — Built the labels (`prepare_data.py`)
- **Training data:** October 2026: 3,957,647 rows, 1,077 stations, 3,689 snapshots.
- **Question per row:** for a station that is installed, accepting returns, and has at least one empty dock now, does its snapshot about **24 minutes later** (window 21–27 min) show **zero** empty docks? 1 = yes (shortage), 0 = no.
- **Why 24 and not 30 minutes:** the archive has a snapshot every 12 minutes, so 24 lands on a real snapshot and 30 falls between two. At 30 minutes only 1,019 labels survive; at 24 we get **3,734,849**.
- **Shortages are rare:** 1.17% of rows (43,694 positives). That rarity drives every modelling choice below.
- **Split by date, not randomly**, so the model is always tested on the future: train Oct 1–18, validation Oct 19–24, test Oct 25–31.

### Step 3 — Trained a baseline model (`features.py`, `train.py`)
Following the professor's advice to *"give a baseline model … and move on to the deployment side quickly"*:
- **Features:** empty docks now, bikes now, capacity, share of docks empty, change in empty docks since the previous snapshot (~12 min earlier), Toronto-local hour and weekday (daylight-saving aware).
- **Model:** one scikit-learn `Pipeline`: scaling + one-hot time features → `LogisticRegression(class_weight="balanced")`. "Balanced" makes the model pay attention to the rare shortages.
- **Baseline to beat:** a simple rule, *"warn if 2 or fewer empty docks"*.
- **Threshold:** chosen on the validation week as the setting that catches the most shortages while keeping precision at least as good as the rule. The test week was scored only once, at the end.
- The whole pipeline is saved as one file (`artifacts/dock_risk.joblib`), so training and the live app always compute features the same way.

### Step 4 — Results on the untouched test week (Oct 25–31)

| | Shortages caught (recall) | Warnings that were real (precision) | Missed shortages |
|---|---|---|---|
| Rule: ≤ 2 empty docks | 80.8% | 10.3% | 1,837 |
| **Logistic regression** | **84.2%** | 10.3% | **1,510** |

- The model catches **327 more shortages** than the rule at the same precision.
- **Why precision is only ~10%:** shortages happen in just 1.1% of cases, so 10% is about 9× better than chance. Raising precision to 20% would drop recall to about 20%. We chose to accept extra warnings, because a **missed shortage (false negative)** leaves the rider stuck at a full station, while a **false warning (false positive)** only costs a short detour.
- Codex later tested bigger models (boosted trees, a neural network, nearby-station and trip data, in `experiments/`). They reached only ~12–13% precision at the same recall, so we kept the simple model.

### Step 5 — Built the app (`app.py`, `gbfs.py`, `templates/`)
- **Live data:** reads Bike Share Toronto's official GBFS v3 feeds (`station_status` + `station_information`) and maps them to the same columns used in training.
- **Home screen:** a full-screen map with a heat layer (packed areas glow orange/red) and a frosted-glass search box in the centre. Picking a station moves the panel to the top with a data table and nearby alternatives, and the map zooms to a pin for that station.
- **Safety rules:** no forecast if the feed is more than 5 minutes old or a station hasn't reported for 30 minutes. The page refreshes every 12 minutes. If no low-risk station is within 1 km, it lists higher-risk ones with a warning.
- **API:** `GET /api/stations`, `GET /api/stations/<id>/prediction`, `GET /health` (JSON).
- **Demo backup:** a replay of a real moment, Oct 27, 2:13 PM, at St. George St / Bloor St W. It had 3 docks, the model said "high risk", and it was actually full 13 minutes later. Open `/?replay=1&station=7002`.

### Step 6 — Checked the work
- 33 automated tests cover the labels, features, model, live-feed parsing, and every app situation (open, full, closed, not reporting, unknown station, feed down).
- An independent reviewer read the whole codebase. It found no critical issues; four real problems were fixed, each with a test first.
- We checked the app in a phone-sized browser on live data and on the replay.

### Step 7 — ML Canvas
All 10 boxes in the shared Google Doc match the app. For the professor's Friday comments:
1. **Impact Simulation** now says which error is which and that false negatives cost more.
2. **Monitoring** was cut off by a formatting problem and is fixed.
3. **Decisions** explains the demo flow: the rider picks a destination station; location is used once ("near me"); there's no continuous GPS tracking.

Operator (Bike Share Toronto / Toronto Parking Authority) is named in Value Proposition and Data Sources.

## 4. How it lines up with what the professor taught

| Professor's guidance | Us |
|---|---|
| Notebook → clean script; separate data / train / evaluate / predict functions (Dec 2) | Yes |
| Isolated virtual environment (Dec 2) | Yes |
| Baseline model first, then deploy quickly (Dec 2) | Yes |
| Prediction API endpoints (Dec 2, Dec 7) | Yes, but with **Flask**, not FastAPI |
| Streamlit for the UI (Dec 7, "I would recommend") | No: custom HTML map instead |
| Docker, then a public cloud URL (Dec 2) | Dockerfile only; not deployed |
| GitHub: each teammate pushes branches, reviews pull requests (Dec 2) | Not yet |
| ML Canvas in the presentation (Dec 2) | Yes |

## 5. Known limitations (say these openly)
- The forecast is for the **station** at a fixed ~24 minutes ahead, **not for a specific rider**. The app doesn't know the rider's route or arrival time.
- Precision is ~10%: most warnings are cautious, not certain.
- Trained and tested on one month (October 2026). Winter or summer may behave differently.
- A station that is closed 24 minutes later is left out of the labels rather than counted as a shortage.

## 6. What's left, and decisions for the team
1. **Deploy to a public URL** (needs a Google Cloud project with billing; the command is in the README).
2. **GitHub:** add everyone (and the professor) as collaborators; from now on, work on branches and merge through reviewed pull requests.
3. **Decide:** keep Flask and explain it (the course modules teach Flask), or add FastAPI and/or a small Streamlit page as the professor recommended on Dec 7.
4. **Canvas tweaks from Anmol:** add "hide predictions when data is stale", name precision/recall/false positives/false negatives in Monitoring, add "validate a retrained model on new dates before switching", and add the rider-vs-station limitation.
5. **Presentation:** use the course template; demo live first, with the St. George replay as backup.

## 7. Run it yourself

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pytest
.venv/bin/python app.py            # http://127.0.0.1:8080
.venv/bin/python -m pytest -q      # 33 tests
```
