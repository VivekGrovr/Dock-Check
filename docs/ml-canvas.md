# ML Canvas — Dock Check (Toronto Bike Share)

Final text for each box, matching what the app actually does. When pasting into the shared Canvas, use the same small font as the other boxes so nothing is cut off.

## Prediction Task
Binary classification for each (station, time) pair. For a Bike Share Toronto station that is accepting returns and has at least one empty dock now: will it have **zero empty docks about 24 minutes later**? The outcome is observed from the station's actual dock count in the snapshot 21–27 minutes later. (24 minutes, not 30: the data has a snapshot every 12 minutes, so 30 minutes falls between snapshots.)

## Decisions
The rider picks their **destination station** (search by name, or "sort by nearest" using their location once — no continuous GPS tracking). The app shows empty docks now and the ~24-minute risk. If the station is full, closed, or **high risk**, it recommends the nearest **low-risk** station within 1 km with a Directions link. If none qualifies, it lists higher-risk nearby stations with a warning. The page refreshes every 12 minutes.

## Value Proposition
Helps Bike Share Toronto riders (the city's docked system, run by the Toronto Parking Authority) avoid arriving at a full station when returning a bike. They check their destination before or during the ride and get a reliable nearby alternative with directions, through a phone web page — no app install needed.

## Data Collection
Historical: Max Halford's `bike-sharing-history` archive of Toronto's public GBFS feed, captured every ~12 minutes since April 2024 (monthly Parquet). Training uses October 2026. Live: the app reads the official GBFS feeds when a rider opens a page (cached 60 s). New months can be added from the archive to retrain.

## Data Sources
- Historical station status: `github.com/MaxHalford/bike-sharing-history` (Toronto archive, Parquet).
- Live status, capacity and location: Bike Share Toronto GBFS v3 — `station_status` and `station_information`.
- Operator: Bike Share Toronto (Toronto Parking Authority), a docked system; its feed is hosted on PBSC Urban Solutions' platform. Dockless services are out of scope (no docks to fill).

## Impact Simulation
- **False positive:** we warn the station will be full, but a dock is still free → the rider takes an unnecessary short detour (usually a few hundred metres).
- **False negative:** we say it's fine, but it fills → the rider reaches a full station with no guidance, loses time searching, and may go over their included ride time.
- **False negatives cost more**, so we maximise recall: the alert threshold catches as many shortages as possible while keeping precision at least as good as the simple "≤ 2 docks" rule.
- **Test week (Oct 25–31):** boosted trees catch 95% of shortages vs 84% (logistic regression) and 81% (rule), all at ~10% precision; missed shortages 519 vs 1,510 vs 1,837; about 9 false warnings per 100 checks. Precision is ~10% because shortages are rare (1.1% base rate) — 9× better than chance. The boosted model could instead run at 20% precision while still catching 77% of shortages (validation week); we keep high recall because misses are the costlier error.

## Making Predictions
Real time, on request: when a rider opens a station page the Flask service fetches the live feed (cached 60 s), computes the features, and scores all ~1,000 stations in well under a second. The page refreshes every 12 minutes. Served as a phone web page and a JSON API, packaged with Docker and deployed to a public cloud URL.

## Building Models
Three approaches compared: the "≤ 2 docks" rule (benchmark), logistic regression, and gradient-boosted trees (scikit-learn HistGradientBoosting, balanced class weights) with a target-encoded station feature. Trained Oct 1–18; model and alert threshold chosen on Oct 19–24; tested once on Oct 25–31. Boosted trees won and are used by the app (trains in under a minute on a laptop). One city-wide model; retrain monthly as new archive months arrive, and switch only if the new model does at least as well on unseen dates.

## Features
Station now: empty docks, bikes, capacity, share of docks empty, change in empty docks since the snapshot ~12 minutes earlier. Time: Toronto-local hour and weekday (daylight-saving aware). Place: latitude/longitude; how packed the stations within 500 m are right now (average share of docks taken, number that are full); and each station's learned tendency to fill (target encoding, cross-fitted to avoid leakage). The same code computes features for training and for live predictions.

## Monitoring
- **Feed health:** age of the last GBFS update, fetch errors, stations not reporting.
- **Prediction quality:** each week, compare alerts with what actually happened 24 minutes later (missed shortages, false warnings).
- **Rider value:** how often the suggested alternative still had a free dock when the rider arrived.
