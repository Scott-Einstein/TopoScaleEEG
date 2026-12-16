"""MI-07 OpenBMI external evaluation or encoder feature export, without fitting.

Run from TopoScaleEEG (or use absolute paths):
    python OpenBMI/openbmi_evaluate.py --device cuda:1
    python OpenBMI/openbmi_evaluate.py --checkpoint path/to/MI-06.pt --limit-runs 1
    python OpenBMI/openbmi_evaluate.py --checkpoint path/to/run_directory
    python OpenBMI/openbmi_evaluate.py --checkpoint pretrain/runs/no_align/mixed/best_encoder.pt
A directory selects all MI-0[1-6].pt files. Passing best_mi_model.pt evaluates
only the previously selected winner. The OpenBMI acq-train files are held out
for inference. No OpenBMI labels are used for normalization or model fitting.
"""
import argparse
import csv
from datetime import datetime
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / 'motor_imagery'))
from mi_dataset import OPENBMI, openbmi_trials, resolve_preprocessing
from mi_evaluate import evaluation_input, predict, write_results
from mi_model import restore_model
from backbone.model import Encoder
from backbone.topology import indices, validate_coords

DEFAULT = (PROJECT / 'motor_imagery/data/motor_imagery/runs'
           / 'no_align_mixed_auto/best_mi_model.pt')


def checkpoints(inputs):
    paths = []
    for source in inputs:
        if source.is_dir():
            candidates = sorted(source.glob('MI-0[1-6].pt'))
            if not candidates:
                candidates = [source / name for name in ('best_mi_model.pt', 'best_encoder.pt')
                              if (source / name).is_file()]
            if not candidates:
                raise FileNotFoundError(f'No recognized .pt files in {source}')
        else:
            candidates = [source]
        for path in candidates:
            path = path.expanduser().resolve(strict=True)
            if path not in paths:
                paths.append(path)
    return paths


def load_job(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or 'motor' not in state.get('domains', {}):
        raise ValueError(f'{path}: expected a TopoScale motor checkpoint')
    stats = state['domains']['motor']
    if state.get('sample_rate', 100) != 100 or len(set(stats['channels'])) != 64:
        raise ValueError(f'{path}: expected 100 Hz and 64 training electrodes')
    if 'model' in state and 'mode' in state:
        if list(state.get('classes', ['left', 'right'])) != ['left', 'right']:
            raise ValueError(f'{path}: unsupported label order')
        mode, norm = evaluation_input(state)
        model = restore_model(state)
        task = f"MI-{state['mode']:02d}"
        coords = None
    elif 'encoder' in state:
        mode = resolve_preprocessing('auto', stats)['input_mode']
        norm = stats
        model = Encoder(**state['model_args'])
        model.load_state_dict(state['encoder'], strict=True)
        coords = stats.get('coords')
        if coords is None:
            coords = state.get('coords')
        if coords is not None:
            validate_coords(stats['channels'], coords)
        task = 'encoder'
    else:
        raise ValueError(f'{path}: missing classifier or pretrained encoder')
    norm = {k: float(norm[k]) for k in ('median_uV', 'iqr_uV')}
    if not np.isfinite(list(norm.values())).all() or norm['iqr_uV'] <= 0:
        raise ValueError(f'{path}: invalid normalization')
    meta = dict(checkpoint=str(path), task=task, preprocessing=resolve_preprocessing(mode, stats),
                normalization=norm, classes=['left', 'right'], acquisition='train')
    print(f'{path} -> {task}, {mode}', flush=True)
    return dict(meta=meta, stats=stats, model=model.eval().to(device), coords=coords, outputs=[])


def align(job, shared, device):
    names = [job['stats']['channels'][i] for i in shared]
    job['meta']['channels'] = names
    if job['meta']['task'] == 'encoder':
        job['left'] = indices(names, ['C3', 'FC3', 'CP3'])
        job['right'] = indices(names, ['C4', 'FC4', 'CP4'])
        if job['coords'] is not None:
            job['coords'] = job['coords'][shared].to(device)
    else:
        job['model'].use_shared_channels(shared)


def extract(job, x, batch):
    """Time/electrode means, concatenated in the same order as MI-05/06."""
    features = []
    for part in x.split(batch):
        z = job['model'](part, coords=job['coords'])
        left = z[:, job['left']].mean(dim=(1, 2))
        right = z[:, job['right']].mean(dim=(1, 2))
        features.append(torch.cat([left, right, left - right], dim=1))
    return torch.cat(features)


@torch.inference_mode()
def run_group(jobs, args):
    # Share BDF reads and filtering only when window, band and electrode order match.
    stats = jobs[0]['stats']
    mode = jobs[0]['meta']['preprocessing']['input_mode']
    runs = openbmi_trials(args.data_dir, stats, mode, dict(median_uV=0., iqr_uV=1.))
    labels, subjects, records = [], [], []
    layout = None
    for n, (uv, y, subject, record, shared) in enumerate(islice(runs, args.limit_runs), 1):
        if layout is None:
            layout = shared
            for job in jobs:
                align(job, shared, args.device)
        elif layout != shared:
            raise ValueError(f'Inconsistent OpenBMI electrodes in {record}')
        data = torch.from_numpy(uv).to(args.device)
        for job in jobs:
            norm = job['meta']['normalization']
            x = (data - norm['median_uV']) / norm['iqr_uV']
            if job['meta']['task'] == 'encoder':
                result = extract(job, x, args.batch_size)
            else:
                result = predict(job['model'], x, args.batch_size)
            if not torch.isfinite(result).all():
                raise ValueError(f"Nonfinite output in {record}, {job['meta']['checkpoint']}")
            job['outputs'].append(result.cpu())
        labels.append(y)
        subjects.extend([subject] * len(y))
        records.extend([record] * len(y))
        print(f'[{mode} run {n}] {record}, {len(y)} trials, {len(layout)} channels', flush=True)
    y = np.concatenate(labels)
    for job in jobs:
        out, meta = job['out'], job['meta']
        out.mkdir(parents=True, exist_ok=True)
        outputs = torch.cat(job.pop('outputs'))
        meta.update(subjects=len(set(subjects)), runs=len(labels), trials=len(y))
        if meta['task'] == 'encoder':
            meta['features'] = ['left', 'right', 'left_minus_right']
            np.savez(out / 'features.npz', features=outputs.numpy(), y=y,
                     subjects=subjects, records=records)
            print(f"{out / 'features.npz'}: {tuple(outputs.shape)}")
        else:
            meta['metrics'] = write_results(out, outputs, y, np.asarray(subjects), records)
        (out / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', '--pt', type=Path, nargs='+', default=[DEFAULT],
                        help='One or more .pt files or MI experiment directories')
    parser.add_argument('--data-dir', type=Path, default=OPENBMI, help='OpenBMI BIDS root')
    parser.add_argument('--out-dir', type=Path, help='New or empty output directory')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda:0 or cuda:1')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--limit-runs', type=int, help='Only process the first N offline recordings')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit_runs is not None and args.limit_runs < 1):
        parser.error('Batch size and run limit must be positive')
    if args.device == 'auto':
        args.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    args.device = torch.device(args.device)
    if args.device.type == 'cuda':
        if (args.device.index or 0) >= torch.cuda.device_count():
            parser.error(f'Unavailable device: {args.device}')
        torch.cuda.set_device(args.device.index or 0)
    out = args.out_dir or HERE / 'outputs' / f"mi07_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f'Choose a new or empty output directory: {out}')
    paths = checkpoints(args.checkpoint)
    print(f'Device {args.device}, output {out}', flush=True)
    groups = {}
    for i, path in enumerate(paths, 1):
        job = load_job(path, args.device)
        job['out'] = out if len(paths) == 1 else out / f'{i:02d}_{path.parent.name}_{path.stem}'
        key = (job['meta']['preprocessing']['input_mode'], tuple(job['stats']['channels']))
        groups.setdefault(key, []).append(job)
    for jobs in groups.values():
        run_group(jobs, args)
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['checkpoint', 'task', 'input_mode', 'subjects', 'runs', 'trials',
                         'accuracy', 'balanced_accuracy', 'macro_f1', 'subject_accuracy', 'output'])
        for jobs in groups.values():
            for job in jobs:
                meta = job['meta']
                scores = meta.get('metrics', {})
                writer.writerow([meta['checkpoint'], meta['task'], meta['preprocessing']['input_mode'],
                                 meta['subjects'], meta['runs'], meta['trials'],
                                 scores.get('acc'), scores.get('ba'), scores.get('f1'),
                                 scores.get('subject_acc'), str(job['out'])])
    print(f"Summary: {out / 'summary.csv'}")


if __name__ == '__main__':
    main()
