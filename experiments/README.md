# Can we warn a Toronto rider 24 minutes before the last dock fills?

The acceptance target is at least **50% alert precision and 90% recall together**. A forecast starts at a station that accepts returns and has at least one free dock. A shortage means zero free docks at the closest operational reading 21–27 minutes later. Each example is a station and forecast time. A rider returning to St. George can make this decision even while its last dock is still free.

## What the Toronto backtests show

The models learned from earlier dates. Each alert setting was selected for the highest precision with at least 90% recall on the validation period and then frozen. Precision is the share of warnings that came true. Recall is the share of observed shortages caught.

| Test period and method | Correct warnings | False warnings | Missed shortages | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Early Dec 2026, original seven inputs, boosted trees with 160 iterations | 1,930 | 21,575 | 171 | 8.21% | 91.86% |
| Same rows and trees, plus location and local time features | 1,961 | 15,520 | 140 | 11.22% | 93.34% |
| Same rows and trees, plus 24/60/120-minute lags and up to six hours of station history | 1,937 | 13,914 | 164 | 12.22% | 92.19% |
| Early Dec 2026, feedforward neural network on the same history | 1,929 | 14,271 | 172 | 11.91% | 91.81% |
| Dec 22–31 2025, location, time and station history | 396 | 5,596 | 51 | 6.61% | 88.59% |
| Dec 22–31 2025, station history, CityBikes changes and official historical trip rates | 395 | 5,268 | 52 | 6.98% | 88.37% |
| Jan 2026, station and nearby-station activity | 1,803 | 23,495 | 183 | 7.13% | 90.79% |
| Jan 2026, predict four future inventory categories (0, 1, 2, 3+ docks) | 1,804 | 23,858 | 182 | 7.03% | 90.84% |

The neural network used two hidden layers (48 and 24 units), Adam and a training-loss stopping criterion. It stopped after 34 epochs for the 2026 cohort and 44 for the 2025 cohort. The combined holiday experiment trained on October and early December 2025. Its matched history-only comparator achieved 6.60% precision and 87.25% recall. [Additional comparison results](additional_comparisons.json)

The early December test had 2,101 shortages in 247,620 forecasts. Matching the 160-iteration baseline, the richer model eliminated 7,661 false warnings and caught seven more shortages. At its 1,937 correct warnings, 50% precision allows at most 1,937 false warnings. Even using these test outcomes to inspect every possible alert setting, the most precise point that retained 90% recall reached 13.23% for this model. This diagnostic measures its ranking on these dates. It gives no performance guarantee for another model or period.

January was evaluated separately on the eligible observations in the Toronto calendar month. There were 1,986 new shortages in 713,637 forecasts. Removing all future observations left the historical and neighborhood inputs identical on a nine-station check (9,760 rows). The separately implemented January label builder matched the project builder on all 5,885 eligible starts in that sample.

## Where the signal comes from

- **Station history.** The longer-history model learns whether the last dock usually stays free, whether the station recently recovered from being full, how much inventory has moved, its location and local time. In early December, only 1,312 of 11,803 one-dock starts ended full. Another 358 shortages began with at least three docks free.
- **Trip records.** Historical station-by-hour arrival and departure rates derived from 1,003,899 official winter 2023 rides modestly improved a matched model. January precision rose from 4.42% to 4.83% with recall above 90% for both. These old rates covered roughly 63% of January station/hour rows. A further model used historical origin–destination routes and travel durations to distribute inferred recent departures across plausible arrival stations. Adding that estimate to the longer-history model produced 6.94% precision and 87.25% recall on late December 2025. Historical rates can be used at prediction time. The actual destination recorded when a future ride ends would leak the answer. [Toronto ridership data](https://open.toronto.ca/dataset/bike-share-toronto-ridership-data/) · [Research on forecasting station availability from journey flows](https://www.research.ed.ac.uk/en/publications/moment-based-availability-prediction-for-bike-sharing-systems/)
- **Finer activity.** CityBikes provides station inventory change records. Exact Toronto station IDs, historical coordinates within 25 metres and collector receipt time at or before each forecast were used for the join. Counts, inventory changes over 5/12/24/60 minutes and the latest reported inventory helped ranking. Tested alone with the seven original features, the additional inputs yielded 7.93% precision and 86.16% recall in January. The monthly files support retrospective reconstruction. Serving these inputs requires collecting the live changes. [CityBikes data](https://data.citybik.es/) · [Publisher's collector and export code](https://github.com/citybikes/analytics)
- **Nearby stations.** The January experiment used the observed inventory and change at up to six surrounding stations within about 800 metres. A study in the San Francisco Bay Area also identified nearby stations and forecast horizon as informative. Its outcome was bike count, so its results do not establish precision for a Toronto zero-dock alert. [Station-level forecasting study](https://arxiv.org/abs/2009.09367)

## Coverage and the rider question

The monthly archive records the scrape commit time. Its Parquet files omit the station's own report timestamp. That field is available in the early December Git snapshots. On those dates 3,392 evaluated starts were older than the app's 30-minute freshness rule, and 65 shortages had a stale start or outcome. A fresh-only sensitivity check moved the two-dock rule's precision from 7.73% to 7.61%. December 2025 also had irregular coverage. Across that archive, roughly 69% of operational starts lacked a future observation within the 21–27 minute window. The early December 2026 figure was under 1%. Repeated station observations overlap. The December sets have also informed earlier experiments. Final validation needs new dates, with separate holiday and commuting-period results. [Archive documentation](https://github.com/MaxHalford/bike-sharing-history/blob/main/ARCHIVES.md) · [GBFS timestamp definitions](https://gbfs.org/documentation/reference/#data-latency)

The broader rider question includes destinations that are already full. On January's 740,484 eligible forecasts across **all** operational stations, warning whenever the destination was already full gave 92.91% precision and 92.63% recall. It caught 24,944 cases that remained full and missed all 1,986 new shortages. Keep both groups visible when reporting results to the professor.

## Decision

The tested new-shortage forecasts have too many false warnings for automatic rerouting under the specified target. The next materially different input to investigate is aggregated information about bikes already heading toward a station, such as opt-in intended destinations and ETAs or an authorized operator feed of incoming trips and rebalancing. Public station-status data omits active-trip destinations. Historical trips can estimate expected flows. Any prospective experiment should log only information actually available at the forecast time, freeze the prediction rule and then score untouched dates. For the app, also measure whether the suggested nearby station had a free dock at the rider's ETA and the added travel distance. This measures the professor's requested outcome separately from the shortage classifier. [GBFS station and vehicle status](https://gbfs.org/documentation/reference/#station_statusjson)

## Reproduce the main experiments

Use the project's Python environment and the public monthly archives below. Save the downloads under the indicated names in `data/winter/`. Keep the original October 2026 source and prepared pairs in `data/` for the early December comparison. Each run creates temporary feature files. The existing app model is separate.

| Local name | Source |
|---|---|
| dec24.parquet | [December 2024](https://storage.googleapis.com/bike-sharing-history/toronto/bike-share-toronto/2024/Dec.parquet) |
| oct25.parquet | [October 2025](https://storage.googleapis.com/bike-sharing-history/toronto/bike-share-toronto/2025/Oct.parquet) |
| dec25.parquet | [December 2025](https://storage.googleapis.com/bike-sharing-history/toronto/bike-share-toronto/2025/Dec.parquet) |
| jan26.parquet | [January 2026](https://storage.googleapis.com/bike-sharing-history/toronto/bike-share-toronto/2026/Jan.parquet) |

For the 2026 experiment, supply a checkout of the archive's `city/toronto` history containing the indicated commit and its December 1–3 ancestors. The script uses the pinned revision. The optional `--include-network` switch fits a small feedforward neural network alongside the tree models. Use `--matched-ablation` for the seven-input and time/location models at 160 iterations. Existing December result files also include the original 100-iteration benchmark. The matched 160-iteration analysis is recorded in the additional comparisons. [December archive revision](https://github.com/MaxHalford/bike-sharing-history/tree/a5e045512d987cc0c39fc81030a0bff73235cebf)

~~~sh
.venv/bin/python experiments/station_history.py 2026 --archives data/winter --git-archive data/winter/toronto-history --output /tmp/early-december.json --include-network --matched-ablation
.venv/bin/python experiments/station_history.py 2025 --archives data/winter --output /tmp/late-december.json --include-network
OMP_NUM_THREADS=2 .venv/bin/python experiments/arrival_risk.py --archives data/winter --output /tmp/january.json
OMP_NUM_THREADS=2 .venv/bin/python experiments/arrival_risk.py --archives data/winter --all-arrivals --output /tmp/all-arrivals.json
~~~

The separate CityBikes and trip-prior comparisons use January's UTC archive boundaries (715,597 rows, 1,987 shortages) and December 15–21 validation. Compare the variants within each experiment. The January neighborhood study uses Toronto month boundaries and December 22–31 validation. CityBikes attribution follows the publisher's terms. Bike-share data by CityBikes contributors and available from [https://data.citybik.es](https://data.citybik.es/).
