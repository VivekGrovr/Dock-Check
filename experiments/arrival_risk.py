"""Compare three 24-minute Toronto dock forecasts on a later, full month.

Supply Max Halford's Toronto Parquet files as dec24.parquet, oct25.parquet,
dec25.parquet and jan26.parquet in --archives. Example from the project root:
    OMP_NUM_THREADS=2 .venv/bin/python experiments/arrival_risk.py \
        --archives data/winter --output experiments/january_results.json
"""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve


TIME = 'committed_at_utc'
DOCKS = 'num_docks_available'
BIKES = 'num_bikes_available'
BASE = [DOCKS, BIKES, 'capacity', 'dock_share', 'dock_trend', 'hour', 'weekday']
CONTEXT = [
    'latitude', 'longitude', 'net_change_hour', 'hours_activity',
    'recent_full_fraction', 'neighbor_fill', 'neighbor_trend',
    'neighbors_almost_full', 'city_fill', 'city_activity',
]
VAL_START = pd.Timestamp('2025-12-22', tz='America/Toronto').timestamp()
TEST_START = pd.Timestamp('2026-01-01', tz='America/Toronto').timestamp()
TEST_END = pd.Timestamp('2026-02-01', tz='America/Toronto').timestamp()


def read_compact(path):
    """Read one archive with compact numeric columns."""
    columns = ['station_id', TIME, DOCKS, BIKES, 'capacity', 'is_installed',
               'is_returning', 'latitude', 'longitude']
    table = pq.read_table(path, columns=columns)
    data = pd.DataFrame()
    for name in columns:
        column = table[name]
        if name == TIME:
            data['seconds'] = column.cast('timestamp[s]').cast('int64').to_numpy()
        elif name == 'station_id':
            data[name] = column.cast('int32').to_numpy()
        elif name in ['latitude', 'longitude']:
            data[name] = column.cast('float32').to_numpy()
        elif name in ['is_installed', 'is_returning']:
            data[name] = column.to_numpy(zero_copy_only=False)
        else:
            data[name] = column.cast('float32').to_numpy()
    # Same missing-state contract as the project labels. Coordinates are optional.
    required = ['station_id', 'seconds', DOCKS, BIKES, 'capacity',
                'is_installed', 'is_returning']
    return data.dropna(subset=required).drop_duplicates(['station_id', 'seconds'],
                                                       keep='last')


def station_features(frame):
    """Build past-only station inputs. Future indices are used only for outcomes."""
    frame = frame.sort_values(['station_id', 'seconds'], ignore_index=True)
    frame['open'] = frame['is_installed'] & frame['is_returning'] & (
        frame['capacity'] > 0)
    time = frame['seconds'].to_numpy()
    docks = frame[DOCKS].to_numpy()
    opened = frame['open'].to_numpy()
    blocks = ['dock_trend', 'net_change_hour', 'hours_activity',
              'recent_full_fraction', 'future_docks']
    arrays = {name: np.full(len(frame), np.nan, np.float32) for name in blocks}
    future_seconds = np.zeros(len(frame), np.int64)
    for _, idx in frame.groupby('station_id', sort=False).indices.items():
        seconds, stock, active = time[idx], docks[idx], opened[idx]
        previous = np.r_[0, np.arange(len(idx) - 1)]
        gap = seconds - seconds[previous]
        change = stock - stock[previous]
        good = (gap >= 360) & (gap <= 1080)
        arrays['dock_trend'][idx] = np.where(good, change, 0)
        # For activity, include only intervals with two active endpoints.
        usable = (gap > 0) & (gap <= 2700) & active & active[previous]
        start = np.searchsorted(seconds, seconds - 3600)
        left = np.minimum(start + 1, np.arange(len(idx)) + 1)
        end = np.arange(1, len(idx) + 1)
        activity = np.r_[0, np.cumsum(np.where(usable, abs(change), 0))]
        minutes = np.r_[0, np.cumsum(np.where(usable, gap, 0))] / 60
        covered = minutes[end] - minutes[left]
        arrays['hours_activity'][idx] = np.divide(
            60 * (activity[end] - activity[left]), covered,
            out=np.full(len(idx), np.nan), where=covered >= 20)
        arrays['net_change_hour'][idx] = np.where(
            (covered >= 20) & active[start], stock - stock[start], np.nan)
        full = np.r_[0, np.cumsum(active & (stock == 0))]
        observations = np.r_[0, np.cumsum(active)]
        arrays['recent_full_fraction'][idx] = (
            (full[end] - full[start]) /
            np.maximum(1, observations[end] - observations[start]))

        target = seconds + 24 * 60
        right = np.searchsorted(seconds, target).clip(0, len(idx) - 1)
        left = (np.searchsorted(seconds, target) - 1).clip(0, len(idx) - 1)
        nearest = np.where(abs(seconds[left] - target) <=
                           abs(seconds[right] - target), left, right)
        matched = (abs(seconds[nearest] - target) <= 180) & active[nearest]
        arrays['future_docks'][idx] = np.where(matched, stock[nearest], np.nan)
        future_seconds[idx] = seconds[nearest]
    for key, value in arrays.items():
        frame[key] = value
    frame['future_seconds'] = future_seconds
    frame['dock_share'] = frame[DOCKS] / frame['capacity'].where(
        frame['capacity'] > 0)
    return frame


def neighborhood_features(frame):
    """Use only currently reporting stations in each timestamp's snapshot."""
    frame = frame.sort_values(['seconds', 'station_id'], ignore_index=True)
    output = {name: np.full(len(frame), np.nan, np.float32) for name in CONTEXT[5:]}
    valid = (frame['open'] & frame['latitude'].notna() &
             frame['longitude'].notna() & (frame[DOCKS] >= 0)).to_numpy()
    fill = (1 - frame['dock_share']).to_numpy()
    change = frame['dock_trend'].to_numpy()
    docks = frame[DOCKS].to_numpy()
    # Local distance approximation in metres at Toronto's latitude.
    coords = frame[['longitude', 'latitude']].to_numpy(dtype='float64')
    coords *= np.array([80400, 111100])
    previous_coords = None
    for _, indices in frame.groupby('seconds', sort=False).indices.items():
        rows = indices[valid[indices]]
        if len(rows) < 2:
            continue
        places = coords[rows]
        if previous_coords is None or not np.array_equal(places, previous_coords):
            tree = cKDTree(places)
            distance, near = tree.query(places, k=min(7, len(rows)))
            mask = ((near != np.arange(len(rows))[:, None]) & (distance <= 800))
            counts = mask.sum(axis=1)
            previous_coords = places
        for name, values in [('neighbor_fill', fill[rows]),
                             ('neighbor_trend', change[rows]),
                             ('neighbors_almost_full', docks[rows] <= 2)]:
            output[name][rows] = np.divide(
                np.where(mask, values[near], 0).sum(axis=1), counts,
                out=np.full(len(rows), np.nan), where=counts > 0)
        output['city_fill'][rows] = fill[rows].mean()
        output['city_activity'][rows] = abs(change[rows]).mean()
    for key, value in output.items():
        frame[key] = value
    return frame


def prepare_month(path, include_full_starts=False):
    frame = neighborhood_features(station_features(read_compact(path)))
    current, future = frame['seconds'], frame['future_seconds']
    bins = [VAL_START, TEST_START, TEST_END]
    split = np.searchsorted(bins, current, side='right')
    future_split = np.searchsorted(bins, future, side='right')
    minimum_docks = 0 if include_full_starts else 1
    keep = (frame['open'] & (frame[DOCKS] >= minimum_docks) & (frame[BIKES] >= 0) &
            (frame['future_docks'] >= 0) & (split == future_split) & (split < 3))
    # The January input starts at 00:35 UTC, before Toronto midnight.
    # Keep validation rows entirely in December's file.
    if path.name == 'jan26.parquet':
        keep &= split == 2
    frame = frame.loc[keep].copy()
    frame['split'] = split[keep]
    local = pd.to_datetime(frame['seconds'], unit='s', utc=True).dt.tz_convert(
        'America/Toronto')
    frame['hour'] = local.dt.hour
    frame['weekday'] = local.dt.day_of_week
    print(path.name, 'eligible rows', len(frame), flush=True)
    return frame[BASE + CONTEXT + ['future_docks', 'split']].reset_index(drop=True)


def precision_at_recall(labels, scores):
    """Find highest measured precision among whole score levels at >=90% recall."""
    precision, recall, levels = precision_recall_curve(labels, scores)
    feasible = np.flatnonzero(recall[:-1] >= 0.90)
    best = feasible[np.argmax(precision[feasible])]
    return float(levels[best])


def evaluate(labels, scores, level):
    alerts = scores >= level
    tp = int((alerts & labels).sum())
    fp = int((alerts & ~labels).sum())
    positives = int(labels.sum())
    return {'precision': tp / max(1, tp + fp), 'recall': tp / positives,
            'true_alerts': tp, 'false_alerts': fp, 'missed': positives - tp,
            'true_negatives': int((~alerts & ~labels).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--all-arrivals', action='store_true',
                        help='Also include stations that already have zero docks.')
    args = parser.parse_args()
    random = np.random.default_rng(42)
    train, validation, test = [], [], []
    for name in ['dec24', 'oct25', 'dec25', 'jan26']:
        month = prepare_month(args.archives / f'{name}.parquet', args.all_arrivals)
        # Randomly retain a fifth of training non-events and every true event.
        # Validation and test retain their complete, natural class proportions.
        training = month['split'].eq(0)
        sample = (month['future_docks'].eq(0) | (random.random(len(month)) < .20))
        train.append(month.loc[training & sample].copy())
        validation.append(month.loc[month['split'].eq(1)].copy())
        test.append(month.loc[month['split'].eq(2)].copy())
        del month
        gc.collect()
    train, validation, test = [pd.concat(parts, ignore_index=True)
                               for parts in (train, validation, test)]
    report = {
        'population': ('all open stations' if args.all_arrivals else
                       'open stations with at least one available dock now'),
        'horizon_minutes': 24, 'matching_tolerance_minutes': 3,
        'train_months': ['December 2024', 'October 2025', 'December 1–21 2025'],
        'validation': 'December 22–31 2025 (Toronto, archive coverage)',
        'test': 'January 2026 (Toronto, archive coverage)',
        'sampled_training_rows': len(train),
        'validation_rows': len(validation), 'test_rows': len(test),
        'validation_events': int(validation.future_docks.eq(0).sum()),
        'test_events': int(test.future_docks.eq(0).sum()),
        'models': {},
    }
    val_event = validation['future_docks'].eq(0).to_numpy()
    test_event = test['future_docks'].eq(0).to_numpy()
    candidates = [('Local boosted trees', BASE, False),
                                  ('Station history and nearby stations',
                                   BASE + CONTEXT, False),
                                  ('Four future dock-count categories',
                                   BASE + CONTEXT, True)]
    starts_full = test[DOCKS].eq(0).to_numpy()
    if args.all_arrivals:
        candidates = [candidates[1]]
        report['persistence_rule'] = evaluate(test_event, starts_full, 1)
    for name, columns, ordinal in candidates:
        print('Fitting', name, flush=True)
        target = (train['future_docks'].clip(upper=3).astype('int8') if ordinal
                  else train['future_docks'].eq(0).astype('int8'))
        model = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=23, min_samples_leaf=90,
            l2_regularization=2, early_stopping=False, random_state=42,
            categorical_features=[c in ['hour', 'weekday'] for c in columns])
        # Give new shortages more influence during learning in all three models.
        weight = np.where(train['future_docks'].eq(0), 4., 1.)
        model.fit(train[columns], target, sample_weight=weight)
        event = int(np.flatnonzero(model.classes_ == (0 if ordinal else 1))[0])
        val_scores = model.predict_proba(validation[columns])[:, event]
        test_scores = model.predict_proba(test[columns])[:, event]
        level = precision_at_recall(val_event, val_scores)
        report['models'][name] = {
            'validation_selected_level': level,
            'validation_at_selected_level': evaluate(val_event, val_scores, level),
            'test_at_selected_level': evaluate(test_event, test_scores, level),
            'test_precision_recall_diagnostic': evaluate(
                test_event, test_scores, precision_at_recall(test_event, test_scores)),
            'test_average_precision': float(average_precision_score(
                test_event, test_scores)),
        }
        if args.all_arrivals:
            for group, mask in [('already_full_now', starts_full),
                                ('at_least_one_dock_now', ~starts_full)]:
                report['models'][name][group] = evaluate(
                    test_event[mask], test_scores[mask], level)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(report['models'][name], flush=True)


if __name__ == '__main__':
    main()
