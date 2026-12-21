"""MI-16. Combine aligned binary predictions with fixed weights and no target fitting."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

import numpy as np
import torch

from mi_evaluate import write_results


PROJECT = Path(__file__).resolve().parents[1]
COMPARISON = PROJECT / 'OpenBMI/outputs/v3_full_comparison'
PRESET = ['01_mixed_auto_v3_MI-06', '05_mixed_auto_v3_MI-13', '13_mixed_auto_v3_teacher_MI-11']


def subject_id(row, record):
    subject = (row.get('subject') or '').strip()
    if not subject:
        match = re.search(r'(?:^|[/\\])sub-([^_/\\]+)', record, re.I) or re.match(r'(S\d+)R\d+', record)
        if not match:
            raise ValueError(f'Cannot infer subject from {record}. Supply a subject column.')
        subject = match.group(1)
    return re.sub('^sub-', '', subject, flags=re.I)


def read_predictions(path):
    keys, probabilities = [], []
    counts = Counter()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            record = row['record'].strip()
            ordinal = counts[record]
            label = int(row['label'])
            probability = float(row['p_right'])
            if not record or label not in (0, 1) or not 0 <= probability <= 1:
                raise ValueError(f'Invalid trial in {path}, line {len(keys)+2}')
            if int(row.get('trial_index', ordinal)) != ordinal:
                raise ValueError(f'Duplicate or out-of-order trial in {path}, record {record}')
            counts[record] += 1
            keys.append((record, ordinal, subject_id(row, record), label))
            probabilities.append(probability)
    if not keys:
        raise ValueError(f'Empty predictions: {path}')
    metadata = path.with_name('metadata.json')
    info = json.loads(metadata.read_text(encoding='utf-8-sig')) if metadata.is_file() else {}
    if info.get('classes', ['left', 'right']) != ['left', 'right']:
        raise ValueError(f'Expected left=0, right=1 in {path}')
    return keys, np.asarray(probabilities), info.get('ea', False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', nargs='+', type=Path, help='Two or more aligned predictions.csv files')
    parser.add_argument('--weights', nargs='+', type=float, help='Fixed nonnegative weights, default equal')
    parser.add_argument('--out-dir', type=Path, default=PROJECT / 'OpenBMI/outputs/v31_MI-16')
    args = parser.parse_args()
    paths = args.predictions or [COMPARISON / name / 'mirror/predictions.csv' for name in PRESET]
    paths = [path.resolve(strict=True) for path in paths]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError('Provide at least two distinct prediction files')
    out = args.out_dir
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f'Choose a new or empty output directory: {out}')
    weights = np.asarray(args.weights or np.ones(len(paths)), dtype=np.float64)
    if len(weights) != len(paths) or (weights < 0).any() or not np.isfinite(weights.sum()) or weights.sum() <= 0:
        raise ValueError('Provide one nonnegative weight per file with a positive finite sum')
    weights /= weights.sum()
    reference, probabilities, ea = read_predictions(paths[0])
    combined = weights[0] * probabilities
    for path, weight in zip(paths[1:], weights[1:]):
        keys, probabilities, aligned = read_predictions(path)
        if keys != reference:
            raise ValueError(f'Inconsistent record, order, subject, trial count or label in {path}')
        if aligned != ea:
            raise ValueError('Keep transductive EA and ordinary inference separate')
        combined += weight * probabilities
    records, _, subjects, labels = zip(*reference)
    if len(set(labels)) != 2:
        raise ValueError('Both classes are required')
    right = torch.from_numpy(combined.clip(0., 1.))
    logits = torch.stack([1. - right, right], dim=1).log()
    scores = write_results(out, logits, np.asarray(labels), np.asarray(subjects), records)
    metadata = dict(task='MI-16', predictions=[str(path) for path in paths], weights=weights.tolist(),
                    classes=['left', 'right'], ea=ea, subjects=len(set(subjects)), trials=len(labels),
                    metrics=scores)
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    summary = dict(task='MI-16', ea=ea, subjects=len(set(subjects)), trials=len(labels),
                   accuracy=scores['acc'], balanced_accuracy=scores['ba'], macro_f1=scores['f1'],
                   subject_accuracy=scores['subject_acc'], left_recall=scores['left_recall'],
                   right_recall=scores['right_recall'], recall_gap=scores['recall_gap'],
                   confusion_matrix=json.dumps(scores['cm']))
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)


if __name__ == '__main__':
    main()
