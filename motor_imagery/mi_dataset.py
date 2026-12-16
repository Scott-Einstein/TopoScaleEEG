"""Prepare left/right imagery data with explicit preprocessing modes."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = PROJECT / 'EEGMMIDB' / 'data'
ARTIFACTS = PROJECT / 'data' / 'motor_imagery'
CACHE_ROOT = ARTIFACTS / 'cache'
DEFAULT_WEIGHTS = PROJECT / 'pretrain' / 'runs' / 'no_align' / 'motor' / 'best_encoder.pt'
INPUT_MODES = ('auto', 'broadband', 'mi')
OPENBMI = PROJECT / 'OpenBMI' / 'data' / 'nm000338'
SPLIT = PROJECT / 'split' / 'motor_split.csv'

PREPROCESSING = {
    'broadband': dict(sample_rate=100, window_samples=400, band_hz=None,
                      tmin_sec=0.0, tmax_sec=4.0),
    'mi': dict(sample_rate=100, window_samples=200, band_hz=[8.0, 30.0],
               tmin_sec=1.0, tmax_sec=3.0),
}


def infer_mode(stats):
    for name, config in PREPROCESSING.items():
        if (stats.get('window_samples') == config['window_samples']
                and stats.get('band_hz') == config['band_hz']):
            return name
    return None


def resolve_preprocessing(requested, stats):
    mode = infer_mode(stats) if requested == 'auto' else requested
    if mode not in PREPROCESSING:
        raise ValueError('Unsupported motor window/band. Specify --input-mode broadband or mi.')
    return dict(PREPROCESSING[mode], input_mode=mode)


def cache_for_mode(mode):
    config = PREPROCESSING[mode]
    return CACHE_ROOT / f"mi_uv_{mode}_{config['window_samples']}.npz"


def process_signal(raw, config):
    raw.resample(config['sample_rate'], verbose='ERROR')
    if config['band_hz'] is not None:
        raw.filter(*config['band_hz'], verbose='ERROR')
    return raw.get_data(units='uV')


def trial_windows(uv, onsets, durations, labels, config, record):
    """Keep complete windows only. A new annotation also ends the current event."""
    rate = config['sample_rate']
    starts = np.rint(np.asarray(onsets) * rate).astype(int)
    limits = np.minimum(np.r_[starts[1:], uv.shape[1]], uv.shape[1])
    offset = round(config['tmin_sec'] * rate)
    for start, limit, duration, label in zip(starts, limits, durations, labels):
        if label not in (0, 1):
            continue
        if duration > 0:
            limit = min(limit, start + round(duration * rate))
        begin = start + offset
        end = begin + config['window_samples']
        if begin < 0 or end > limit:
            continue
        trial = uv[:, begin:end]
        if not np.isfinite(trial).all():
            raise ValueError(f'Invalid EEG in {record} at sample {begin}')
        yield trial.astype(np.float32), label


def read_groups():
    groups = {}
    with SPLIT.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            subject, role = row['subject'], row['split']
            if subject in groups or role not in ('ssl_train', 'ssl_val', 'val', 'test'):
                raise ValueError(f'Invalid split for {subject}: {role}')
            groups[subject] = 'train' if role.startswith('ssl_') else role
    if [list(groups.values()).count(k) for k in ('train', 'val', 'test')] != [76, 16, 17]:
        raise ValueError(f'Unexpected subject counts in {SPLIT}')
    return groups


def build_cache(data_dir, cache, input_mode='mi'):
    import mne

    mne.set_log_level('ERROR')
    preprocessing = resolve_preprocessing(input_mode, {})
    total = 0
    groups = read_groups()
    manifest = Path(mne.__file__).parent / 'data' / 'eegbci_checksums.txt'
    hashes = dict(line.split() for line in manifest.read_text().splitlines() if line.strip())
    names = None
    trials, targets, records = [], [], []
    for subject in sorted(groups):
        for run in (4, 8, 12):
            rec = f'{subject}R{run:02}'
            relative = f'{subject}/{rec}.edf'
            path = data_dir / relative
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[relative]:
                raise ValueError(f'SHA-256 mismatch: {path}')
            raw = mne.io.read_raw_edf(path, preload=True)
            raw.rename_channels(lambda name: name.strip('. ').upper())
            if names is None:
                names = sorted(raw.ch_names)
            if len(names) != 64 or sorted(raw.ch_names) != names or raw.info['sfreq'] not in (128, 160):
                raise ValueError(f'Unexpected channels or sampling rate: {path}')
            raw.reorder_channels(names)
            uv = process_signal(raw, preprocessing)
            ann = raw.annotations
            labels = [{'T1': 0, 'T2': 1}.get(key) for key in ann.description]
            if not {0, 1}.issubset(labels):
                raise ValueError(f'Missing T1/T2 events: {path}')
            total += sum(label is not None for label in labels)
            for trial, label in trial_windows(uv, ann.onset - raw.first_time, ann.duration,
                                              labels, preprocessing, rec):
                trials.append(trial)
                records.append(rec)
                # Store the class only for windows that passed the boundary checks.
                targets.append(label)
    print(f'Skipped {total - len(trials)} / {total} incomplete trials')
    if not trials:
        raise ValueError('No complete EEGMMIDB trials')
    cache.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
        np.savez(tmp, uv=np.stack(trials), y=np.asarray(targets, dtype=np.int64),
                 r=records, channels=names, source=str(data_dir.resolve()),
                 input_mode=input_mode, sample_rate=preprocessing['sample_rate'],
                 window_samples=preprocessing['window_samples'],
                 band_hz=np.asarray(preprocessing['band_hz'] or [], dtype=np.float32),
                 tmin_sec=preprocessing['tmin_sec'], tmax_sec=preprocessing['tmax_sec'],
                 checked_records=sorted(f'{s}R{j:02}' for s in groups for j in (4, 8, 12)))
    Path(tmp.name).replace(cache)
    print(f'Cached {len(trials)} trials in {cache}')


def normalize(x, stats):
    if not np.isfinite(stats['median_uV']) or not np.isfinite(stats['iqr_uV']) or stats['iqr_uV'] <= 0:
        raise ValueError('Invalid motor median or IQR')
    x -= stats['median_uV']
    x /= stats['iqr_uV']
    return x


def load_trials(data_dir, cache, stats, input_mode='auto', normalization=None):
    config = resolve_preprocessing(input_mode, stats)
    mode = config['input_mode']
    cache = cache or cache_for_mode(mode)
    if not cache.exists():
        build_cache(data_dir, cache, mode)
    groups = read_groups()
    expected = {f'{s}R{j:02}' for s in groups for j in (4, 8, 12)}
    with np.load(cache) as data:
        if data['source'].item() != str(data_dir.resolve()):
            raise ValueError('Cache belongs to another data directory. Use a different --cache.')
        if 'input_mode' not in data:
            # The original mi_uv.npz was always 100 Hz, FIR 8-30 Hz, [1, 3).
            if mode != 'mi' or cache.name != 'mi_uv.npz':
                raise ValueError(f'Unverified cache {cache} for {mode}. Use a new --cache.')
        else:
            for key, value in config.items():
                if key not in data or data[key].tolist() != ([] if value is None else value):
                    raise ValueError(f'Cache {cache} has incompatible {key}. Use a different --cache.')
        names = data['channels'].tolist()
        y, r = data['y'], data['r']
        checked = set(data['checked_records']) if 'checked_records' in data else set(r)
        if checked != expected or not set(r) <= expected:
            raise ValueError(f'Unexpected EEGMMIDB records in {cache}')
        x = data['uv'].astype(np.float32, copy=False)
    names = [n.upper().rstrip('.') for n in names]
    target = [n.upper().rstrip('.') for n in stats['channels']]
    if len(set(target)) != 64 or set(target) != set(names) or len(target) != len(names) or len(names) != 64:
        raise ValueError('Checkpoint and EEGMMIDB channels do not match')
    if names != target:
        x = x[:, [names.index(name) for name in target]]
    if len(r) != len(y) or x.shape != (len(y), 64, config['window_samples']) or not np.isfinite(x).all():
        raise ValueError(f'Invalid trials in {cache}')
    s = np.asarray([rec[:4] for rec in r])
    g = np.asarray([groups[subj] for subj in s])
    for role in ('train', 'val', 'test'):
        labels = y[g == role]
        if set(labels) != {0, 1}:
            raise ValueError(f'Expected binary labels in {role}')
        print(f'{role}: {len(labels)} trials, left/right = {np.bincount(labels).tolist()}')
    if normalization is None:
        if infer_mode(stats) == mode:
            normalization = stats
        else:
            # Use only the current training split, even when the cache predates a split change.
            q1, median, q3 = np.percentile(x[g == 'train'], [25, 50, 75], overwrite_input=True)
            normalization = dict(median_uV=float(median), iqr_uV=float(q3 - q1))
    norm = {k: float(normalization[k]) for k in ('median_uV', 'iqr_uV')}
    return normalize(x, norm), y, s, g, r, dict(preprocess=config, normalization=norm)


def openbmi_trials(root, stats, input_mode='auto', normalization=None):
    """MI-07. Yield one offline run at a time, ordered by shared electrode names."""
    sys.path.insert(0, str(PROJECT))
    from OpenBMI.scripts.openbmi_io import CLASSES, find_runs, load_raw

    preprocessing = resolve_preprocessing(input_mode, stats)
    normalization = normalization or stats
    runs = find_runs(root, acq=['train'])
    if not runs:
        raise FileNotFoundError(f'No OpenBMI acq-train EEG signals in {root}')
    target = [n.upper().rstrip('.') for n in stats['channels']]
    for run in runs:
        with run['channels'].open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        names = [row['name'].strip().upper().rstrip('.') for row in rows]
        picks = {name: i for i, (name, row) in enumerate(zip(names, rows))
                 if row['type'].upper() == 'EEG'}
        shared = [i for i, name in enumerate(target) if name in picks]
        if not shared or len(names) != len(set(names)):
            raise ValueError(f"Invalid OpenBMI channels: {run['channels']}")
        with load_raw(run, preload=False) as raw:
            if len(names) != len(raw.ch_names):
                raise ValueError(f"OpenBMI channel count mismatch: {run['eeg']}")
            raw.pick([picks[target[i]] for i in shared])
            raw.load_data(verbose='ERROR')
            uv = process_signal(raw, preprocessing)
        with run['events'].open(encoding='utf-8-sig') as f:
            events = list(csv.DictReader(f, delimiter='\t'))
        onsets = [float(row['onset']) for row in events]
        durations = [float(row['duration']) if row.get('duration') not in ('', 'n/a', None)
                     else 0 for row in events]
        label_map = {**dict(zip(CLASSES, (0, 1))), '1': 0, '2': 1}
        labels = [label_map.get(row.get('trial_type', row.get('value', '')).strip().lower())
                  for row in events]
        trials = list(trial_windows(uv, onsets, durations, labels, preprocessing, run['events']))
        if not trials:
            raise ValueError(f"No complete OpenBMI trials: {run['events']}")
        x = np.stack([trial for trial, _ in trials])
        y = np.asarray([label for _, label in trials], dtype=np.int64)
        yield normalize(x, normalization), y, str(run['subject']), run['eeg'].stem, shared


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--input-mode', choices=INPUT_MODES, default='auto')
    parser.add_argument('--pretrained', type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    mode = args.input_mode
    if mode == 'auto':
        from mi_model import load_pretrained
        stats = load_pretrained(args.pretrained)['domains']['motor']
        mode = resolve_preprocessing(mode, stats)['input_mode']
    cache = args.cache or cache_for_mode(mode)
    if cache.exists():
        with np.load(cache) as data:
            cached = data['input_mode'].item() if 'input_mode' in data else None
            if cached != mode or data['source'].item() != str(args.data_dir.resolve()):
                parser.error(f'Refusing to overwrite incompatible cache {cache}')
    build_cache(args.data_dir, cache, mode)
