"""Evaluate a saved MI classifier on EEGMMIDB or OpenBMI (MI-07)."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mi_dataset import DATA, INPUT_MODES, OPENBMI, load_trials, openbmi_trials, resolve_preprocessing
from mi_model import restore_model


def metrics(y, pred, subjects):
    cm = np.bincount(2 * y + pred, minlength=4).reshape(2, 2)
    if not cm.sum(1).all():
        raise ValueError('Both left and right labels are required for balanced accuracy')
    correct = y == pred
    per_subject = [correct[subjects == s].mean() for s in np.unique(subjects)]
    return dict(acc=float(correct.mean()), ba=float((cm.diagonal() / cm.sum(1)).mean()),
                f1=float((2 * cm.diagonal() / (cm.sum(1) + cm.sum(0))).mean()),
                subject_acc=float(np.mean(per_subject)), cm=cm.tolist())


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16,
                          enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported())


@torch.no_grad()
def predict(net, x, batch):
    net.eval()
    with autocast(x.device):
        return torch.cat([net(a).float() for a in x.split(batch)])


def write_results(out, logits, y, subjects, records):
    out.mkdir(parents=True, exist_ok=True)
    pred = logits.argmax(1).numpy()
    scores = metrics(y, pred, subjects)
    with (out / 'predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['record', 'label', 'prediction', 'p_right'])
        writer.writerows(zip(records, y, pred, logits.softmax(1)[:, 1].numpy()))
    correct = y == pred
    with (out / 'subjects.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subject', 'trials', 'accuracy'])
        for subj in np.unique(subjects):
            mask = subjects == subj
            writer.writerow([subj, mask.sum(), correct[mask].mean()])
    (out / 'metrics.json').write_text(json.dumps(scores, indent=2))
    print(f'{out}: {scores}')
    return scores


def evaluate_test(model, trials, device, batch, out):
    x, y, subjects, split, records, _ = trials
    test = split == 'test'
    logits = predict(model, torch.from_numpy(x[test]).to(device), batch).cpu()
    return write_results(out, logits, y[test], subjects[test], records[test])


def evaluate_openbmi(model, stats, root, device, batch, out, mode, normalization):
    logits, labels, subjects, records = [], [], [], []
    layout = None
    for x, y, subj, rec, shared in openbmi_trials(root, stats, mode, normalization):
        if layout is None:
            layout = shared
            model.use_shared_channels(shared)
            print(f'OpenBMI: {len(shared)} shared EEG channels')
        elif layout != shared:
            raise ValueError(f'Inconsistent OpenBMI layout in {rec}')
        logits.append(predict(model, torch.from_numpy(x).to(device), batch).cpu())
        labels.append(y)
        subjects.extend([subj] * len(y))
        records.extend([rec] * len(y))
    return write_results(out, torch.cat(logits), np.concatenate(labels), np.asarray(subjects), records)


def evaluation_input(saved, requested='auto'):
    meta = saved.get('preprocessing')
    if meta is None:
        mode = 'mi'
        stats = saved['domains']['motor']
        norm = {key: stats[key] for key in ('median_uV', 'iqr_uV')}
    else:
        config = meta['preprocess']
        mode = config['input_mode']
        if config != resolve_preprocessing(mode, {}):
            raise ValueError('Unsupported saved preprocessing settings')
        norm = meta['normalization']
    if requested not in ('auto', mode):
        raise ValueError(f'Checkpoint was trained with {mode}, requested {requested}')
    return mode, norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='best_mi_model.pt')
    parser.add_argument('--dataset', choices=['eegmmidb', 'openbmi'], default='eegmmidb')
    parser.add_argument('--data-dir', type=Path, help='Override the selected dataset root')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--input-mode', choices=INPUT_MODES, default='auto',
                        help='Use the saved training mode or verify an explicit match')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device.index or 0)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = restore_model(saved).to(device)
    stats = saved['domains']['motor']
    mode, norm = evaluation_input(saved, args.input_mode)
    print(f'Input: {mode}, normalization={norm}')
    out = args.out_dir or args.checkpoint.parent / f'{args.checkpoint.stem}_{args.dataset}'
    if args.dataset == 'openbmi':
        evaluate_openbmi(model, stats, args.data_dir or OPENBMI, device, args.batch_size, out, mode, norm)
    else:
        trials = load_trials(args.data_dir or DATA, args.cache, stats, mode, norm)
        evaluate_test(model, trials, device, args.batch_size, out)


if __name__ == '__main__':
    main()
