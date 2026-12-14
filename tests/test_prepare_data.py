import pandas as pd

from prepare_data import build_pairs, assign_split


def make_rows(rows):
    df = pd.DataFrame(rows, columns=["station_id", "minute", "docks", "bikes", "installed", "returning"])
    df["committed_at_utc"] = pd.Timestamp("2026-10-05 12:00", tz="UTC") + pd.to_timedelta(df["minute"], unit="min")
    df["num_docks_available"] = df["docks"]
    df["num_bikes_available"] = df["bikes"]
    df["capacity"] = 20
    df["lat"] = 43.65 + df["station_id"].map(lambda sid: 0.05 * (ord(sid) - ord("A")))
    df["lon"] = -79.38
    df["is_installed"] = df["installed"]
    df["is_returning"] = df["returning"]
    df["is_renting"] = True
    return df.drop(columns=["minute", "docks", "bikes", "installed", "returning"])


def label_for(pairs, station_id, minute):
    t = pd.Timestamp("2026-10-05 12:00", tz="UTC") + pd.Timedelta(minutes=minute)
    hit = pairs[(pairs["station_id"] == station_id) & (pairs["committed_at_utc"] == t)]
    return None if hit.empty else int(hit["label"].iloc[0])


def test_future_zero_docks_is_positive_and_positive_count_is_negative():
    df = make_rows([
        ("A", 0, 3, 17, True, True), ("A", 24, 0, 20, True, True),
        ("B", 0, 5, 15, True, True), ("B", 24, 4, 16, True, True),
    ])
    pairs = build_pairs(df)
    assert label_for(pairs, "A", 0) == 1
    assert label_for(pairs, "B", 0) == 0


def test_missing_closed_or_out_of_window_future_has_no_label():
    df = make_rows([
        ("A", 0, 3, 17, True, True),                                   # nothing after
        ("B", 0, 3, 17, True, True), ("B", 24, 0, 20, True, False),    # future not returning
        ("C", 0, 3, 17, True, True), ("C", 31, 0, 20, True, True),     # outside 21-27 window
    ])
    pairs = build_pairs(df)
    assert label_for(pairs, "A", 0) is None
    assert label_for(pairs, "B", 0) is None
    assert label_for(pairs, "C", 0) is None


def test_ineligible_start_rows_are_dropped():
    df = make_rows([
        ("A", 0, 0, 20, True, True), ("A", 24, 0, 20, True, True),     # already full now
        ("B", 0, 3, 17, False, True), ("B", 24, 0, 20, True, True),    # not installed now
    ])
    pairs = build_pairs(df)
    assert label_for(pairs, "A", 0) is None
    assert label_for(pairs, "B", 0) is None


def test_nearest_future_snapshot_wins_and_exact_tie_takes_earlier():
    df = make_rows([
        ("A", 0, 3, 17, True, True), ("A", 22, 0, 20, True, True), ("A", 25, 2, 18, True, True),
        ("B", 0, 3, 17, True, True), ("B", 22, 0, 20, True, True), ("B", 26, 2, 18, True, True),
    ])
    pairs = build_pairs(df)
    assert label_for(pairs, "A", 0) == 0   # 25 is nearer to 24 than 22
    assert label_for(pairs, "B", 0) == 1   # 22 and 26 tie, earlier wins


def test_trend_uses_previous_snapshot_within_6_to_18_minutes():
    df = make_rows([
        ("A", 0, 8, 12, True, True), ("A", 12, 5, 15, True, True), ("A", 36, 1, 19, True, True),
        ("B", 0, 8, 12, True, True), ("B", 30, 5, 15, True, True), ("B", 54, 1, 19, True, True),
    ])
    pairs = build_pairs(df)
    a = pairs[(pairs["station_id"] == "A") & (pairs["num_docks_available"] == 5)]
    b = pairs[(pairs["station_id"] == "B") & (pairs["num_docks_available"] == 5)]
    assert a["dock_trend"].iloc[0] == -3
    assert b["dock_trend"].iloc[0] == 0    # previous snapshot 30 min back is too old


def test_split_by_utc_date():
    assert assign_split(pd.Timestamp("2026-10-18 23:59", tz="UTC")) == "train"
    assert assign_split(pd.Timestamp("2026-10-19 00:00", tz="UTC")) == "validation"
    assert assign_split(pd.Timestamp("2026-10-25 00:00", tz="UTC")) == "test"


def test_pairs_carry_neighbourhood_features():
    df = make_rows([
        ("A", 0, 3, 17, True, True), ("A", 24, 0, 20, True, True),
        ("B", 0, 5, 15, True, True), ("B", 24, 4, 16, True, True),
    ])
    pairs = build_pairs(df)
    assert {"nearby_fullness", "nearby_full", "lat", "lon"} <= set(pairs.columns)


def test_build_pairs_supports_each_requested_horizon():
    df = make_rows([
        ("A", 0, 5, 15, True, True), ("A", 12, 0, 20, True, True),
        ("B", 0, 5, 15, True, True), ("B", 24, 0, 20, True, True),
        ("C", 0, 5, 15, True, True), ("C", 36, 0, 20, True, True),
    ])
    assert label_for(build_pairs(df, horizon_minutes=12), "A", 0) == 1
    assert label_for(build_pairs(df, horizon_minutes=24), "B", 0) == 1
    assert label_for(build_pairs(df, horizon_minutes=36), "C", 0) == 1
