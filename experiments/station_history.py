"""Test causal station history for 24-minute full-dock warnings."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import subprocess
import sys
import time

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '2')

import numpy as np
import pandas as pd
from sklearn import ensemble, impute, metrics, neural_network, pipeline, preprocessing

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import prepare_data

DECEMBER_REVISION = 'a5e045512d987cc0c39fc81030a0bff73235cebf'
BASE = ['num_docks_available', 'num_bikes_available', 'capacity', 'dock_share',
        'dock_trend', 'hour', 'weekday']
EXTRA = ['dock_lag_24', 'dock_lag_60', 'dock_lag_120', 'change_60',
         'mean_120', 'minimum_120', 'zero_fraction_120', 'activity_120',
         'falling_fraction_120', 'history_count_120', 'mean_360',
         'latitude', 'longitude', 'minute_sin', 'minute_cos', 'weekend']
AUDIT = []


def history_features(frame):
    """Compute station-only history ending at each observation, never after it."""
    result = np.full((len(frame), 11), np.nan, dtype=np.float32)
    for _, indices in frame.groupby('station_id', sort=False).indices.items():
        part = frame.iloc[indices]
        stamps = part.committed_at_utc.dt.as_unit('ns').astype('int64').to_numpy() / 60e9
        docks = part.num_docks_available.to_numpy(dtype=np.float32)
        for column, minutes in enumerate((24, 60, 120)):
            past = np.searchsorted(stamps, stamps - minutes, side='right') - 1
            valid = past >= 0
            valid &= stamps - stamps[np.maximum(past, 0)] <= minutes + 18
            assert np.all(stamps[np.maximum(past[valid], 0)] <= stamps[valid] - minutes)
            result[indices[valid], column] = docks[past[valid]]
        result[indices, 3] = docks - result[indices, 1]
        series = pd.Series(docks, index=pd.DatetimeIndex(part.committed_at_utc))
        rolling = series.rolling('120min', min_periods=2)
        result[indices, 4] = rolling.mean().to_numpy()
        result[indices, 5] = rolling.min().to_numpy()
        result[indices, 6] = series.eq(0).rolling('120min', min_periods=2).mean().to_numpy()
        delta = series.diff()
        # Exclude transitions across missing history; no assumed activity over gaps.
        delta.iloc[np.flatnonzero(np.r_[True, np.diff(stamps) > 18])] = np.nan
        result[indices, 7] = delta.abs().rolling('120min', min_periods=2).sum().to_numpy()
        result[indices, 8] = delta.lt(0).where(delta.notna()).rolling('120min', min_periods=2).mean().to_numpy()
        result[indices, 9] = rolling.count().to_numpy()
        result[indices, 10] = series.rolling('360min', min_periods=2).mean().to_numpy()
    return pd.DataFrame(result, columns=EXTRA[:11])


def load_git(repository):
    """Read only successful Toronto scrapes through the fixed test revision."""
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repository), *args])
    station_path = 'data/stations/toronto/bike-share-toronto.geojson'
    scrape_path = 'data/scrapes/stations/toronto.json'
    revision = git('rev-parse', DECEMBER_REVISION).decode().strip()
    commits = git('log', '--reverse', '--format=%H %cI',
                  '--since=2026-12-01T05:00:00Z', revision, '--', station_path,
                  scrape_path).decode().splitlines()
    frames = []
    for line in commits:
        commit, stamp = line.split(' ', 1)
        metadata = json.loads(git('show', f'{commit}:{scrape_path}'))
        system = next((item for item in metadata['systems']
                       if item.get('provider_slug') == 'bike-share-toronto'), None)
        if not system or system.get('status') != 'ok':
            continue
        geojson = json.loads(git('show', f'{commit}:{station_path}'))
        frame = pd.DataFrame({**item['properties'],
                              'longitude': item['geometry']['coordinates'][0],
                              'latitude': item['geometry']['coordinates'][1]}
                             for item in geojson['features'])
        frame['committed_at_utc'] = pd.Timestamp(stamp).tz_convert('UTC')
        frames.append(frame)
    AUDIT.append({'git_revision': revision, 'git_snapshots': len(frames)})
    return pd.concat(frames, ignore_index=True)


def make_cache(work, name, path, splitter, repository=None):
    destination = work / f'{name}.parquet'
    print('Preparing', name, flush=True)
    frame = (pd.read_parquet(path, columns=prepare_data.COLUMNS + ['latitude', 'longitude'])
             if path else load_git(repository))
    frame = prepare_data.clean_snapshots(frame)
    for column in ['num_docks_available', 'num_bikes_available', 'capacity',
                   'latitude', 'longitude']:
        frame[column] = frame[column].astype('float32')
    # Verify prefix invariance on actual station rows independently of labels.
    first = frame.loc[frame.station_id.eq(frame.station_id.iloc[0])].reset_index(drop=True)
    cutoff = min(100, len(first) // 2)
    full = history_features(first)
    prefix = history_features(first.iloc[:cutoff])
    np.testing.assert_allclose(full.iloc[:cutoff], prefix, equal_nan=True)
    AUDIT.append({'source': name, 'raw_rows': len(frame),
                  'prefix_rows_checked': cutoff, 'prefix_invariance': True})
    history = history_features(frame)
    frame[EXTRA[:11]] = history
    del history
    with patch.object(prepare_data, 'assign_split', splitter):
        pairs = prepare_data.build_pairs(frame)
    del frame
    gc.collect()
    local = pairs.committed_at_utc.dt.tz_convert('America/Toronto')
    pairs['dock_share'] = pairs.num_docks_available / pairs.capacity
    pairs['hour'] = local.dt.hour.astype('int8')
    pairs['weekday'] = local.dt.day_of_week.astype('int8')
    minute_of_day = local.dt.hour * 60 + local.dt.minute
    pairs['minute_sin'] = np.sin(2 * np.pi * minute_of_day / 1440)
    pairs['minute_cos'] = np.cos(2 * np.pi * minute_of_day / 1440)
    pairs['weekend'] = (local.dt.day_of_week >= 5).astype('int8')
    assert (pairs.num_docks_available > 0).all()
    assert (pairs.future_time > pairs.committed_at_utc).all()
    assert ((pairs.future_time - pairs.committed_at_utc).dt.total_seconds() / 60).between(21, 27).all()
    if name == 'oct26':
        baseline = pd.read_parquet(PROJECT / 'data/pairs.parquet', columns=['station_id', 'committed_at_utc', 'label', 'dock_trend', 'split'])
        pd.testing.assert_frame_equal(
            pairs[baseline.columns].reset_index(drop=True), baseline.reset_index(drop=True),
            check_dtype=False)
        AUDIT.append({'oct26_existing_pairs_exact_match': True, 'rows': len(baseline)})
    columns = ['station_id', 'committed_at_utc', 'split', 'label'] + BASE + EXTRA
    pairs[BASE + EXTRA] = pairs[BASE + EXTRA].astype('float32')
    pairs['label'] = pairs.label.astype('int8')
    pairs[columns].to_parquet(destination, index=False)
    print('Cached', name, len(pairs), flush=True)
    return destination


def splits_2025(stamp):
    if stamp < pd.Timestamp('2025-12-15 05:00:00Z'):
        return 'train'
    if stamp < pd.Timestamp('2025-12-22 05:00:00Z'):
        return 'validation'
    return 'test'


def rows(path, split=None):
    return pd.read_parquet(path, filters=[('split', '=', split)] if split else None)


def operating_metrics(y, score, cutoff):
    predicted = score >= cutoff
    tn, fp, fn, tp = metrics.confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {'precision': float(tp / max(1, tp + fp)),
            'recall': float(tp / max(1, tp + fn)),
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
            'alerts': int(predicted.sum()), 'threshold': float(cutoff)}


def best_high_recall(y, score):
    precision, recall, thresholds = metrics.precision_recall_curve(y, score)
    eligible = np.flatnonzero(recall[:-1] >= .90)
    index = eligible[np.argmax(precision[eligible])]
    return operating_metrics(y, score, thresholds[index])


def summary(frame):
    keys = pd.util.hash_pandas_object(frame[['station_id', 'committed_at_utc', 'label']], index=False).to_numpy()
    return {'rows': len(frame), 'positives': int(frame.label.sum()),
            'prevalence': float(frame.label.mean()),
            'first_utc': str(frame.committed_at_utc.min()),
            'last_utc': str(frame.committed_at_utc.max()),
            'cohort_sha256': hashlib.sha256(keys.tobytes()).hexdigest()}


def fit_network(training, columns):
    """Fit a small feedforward network on past-only station history."""
    model = pipeline.make_pipeline(
        impute.SimpleImputer(strategy='median', add_indicator=True),
        preprocessing.StandardScaler(),
        neural_network.MLPClassifier(
            hidden_layer_sizes=(48, 24), batch_size=1024, alpha=0.01,
            learning_rate_init=.001, max_iter=150, tol=.0003,
            n_iter_no_change=8, random_state=42))
    # Keep all events and a uniform sample of training non-events.
    # Both evaluation periods keep every eligible row.
    rng = np.random.default_rng(42)
    selected = training.label.eq(1) | (rng.random(len(training)) < .08)
    model.fit(training.loc[selected, columns], training.loc[selected, 'label'])
    return model


def run(mode, archive, repository, work, output, include_network, ablation):
    if mode == '2025':
        fall = make_cache(work, 'oct25', archive / 'oct25.parquet', splits_2025)
        previous = make_cache(work, 'dec24', archive / 'dec24.parquet', splits_2025)
        december = make_cache(work, 'dec25', archive / 'dec25.parquet', splits_2025)
        training = pd.concat([rows(fall), rows(previous), rows(december, 'train')], ignore_index=True)
        validation, test = rows(december, 'validation'), rows(december, 'test')
    else:
        fall = make_cache(work, 'oct26', PROJECT / 'data/toronto_2026_oct.parquet', prepare_data.assign_split)
        december = make_cache(work, 'dec25all', archive / 'dec25.parquet', lambda stamp: 'train')
        current = make_cache(work, 'dec26', None, lambda stamp: 'test', repository)
        training = pd.concat([rows(fall, 'train'), rows(december)], ignore_index=True)
        validation, test = rows(fall, 'validation'), rows(current)
    report = {'mode': mode, 'target': 'zero docks 24 +/- 3 minutes later; current docks > 0',
              'training': summary(training), 'validation': summary(validation),
              'test': summary(test), 'models': {}}
    print(json.dumps({key: value for key, value in report.items() if key != 'models'}), flush=True)
    candidates = [('seasonal_baseline', BASE, 100), ('causal_history', BASE + EXTRA, 160)]
    if ablation:
        candidates.extend([('same_iterations_baseline', BASE, 160),
                           ('time_location', BASE + EXTRA[11:], 160)])
    if include_network:
        candidates.append(('neural_history', BASE + EXTRA, None))
    for name, columns, iterations in candidates:
        started = time.monotonic()
        print('Fitting', mode, name, len(training), len(columns), flush=True)
        if name == 'neural_history':
            model = fit_network(training, columns)
        else:
            model = ensemble.HistGradientBoostingClassifier(
                max_iter=iterations, max_leaf_nodes=15, min_samples_leaf=150,
                categorical_features=[c in ['hour', 'weekday'] for c in columns],
                class_weight='balanced', l2_regularization=1,
                early_stopping=False, random_state=42)
            model.fit(training[columns], training.label)
        validation_scores = model.predict_proba(validation[columns])[:, 1]
        test_scores = model.predict_proba(test[columns])[:, 1]
        validation_choice = best_high_recall(validation.label, validation_scores)
        result = {'feature_columns': columns, 'fit_seconds': time.monotonic() - started,
                  'validation_selected': validation_choice,
                  'test_at_validation_threshold': operating_metrics(test.label, test_scores, validation_choice['threshold']),
                  'test_oracle_recall90_diagnostic_only': best_high_recall(test.label, test_scores),
                  'test_average_precision': float(metrics.average_precision_score(test.label, test_scores)),
                  'validation_average_precision': float(metrics.average_precision_score(validation.label, validation_scores))}
        if name == 'neural_history':
            result['training_epochs'] = int(model[-1].n_iter_)
        report['models'][name] = result
        print(json.dumps(result), flush=True)
        del model
        gc.collect()

    report['input_checks'] = AUDIT
    output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('year', choices=['2025', '2026'])
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--git-archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-network', action='store_true')
    parser.add_argument('--matched-ablation', action='store_true')
    args = parser.parse_args()
    if args.year == '2026' and args.git_archive is None:
        parser.error('--git-archive is required for the 2026 test')
    with TemporaryDirectory(prefix='toronto-dock-history-') as directory:
        run(args.year, args.archives, args.git_archive, Path(directory), args.output,
            args.include_network, args.matched_ablation)
