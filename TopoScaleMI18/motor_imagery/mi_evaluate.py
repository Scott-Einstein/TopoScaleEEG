"""Evaluate a saved MI classifier on EEGMMIDB or OpenBMI."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mi_dataset import DATA, INPUT_MODES, OPENBMI, align_records, euclidean_align, load_trials, openbmi_trials, resolve_preprocessing, mirror_indices
from mi_model import restore_model


def metrics(y, pred, subjects):
    cm = np.bincount(2 * y + pred, minlength=4).reshape(2, 2)
    if not cm.sum(1).all():
        raise ValueError('Both left and right labels are required for balanced accuracy')
    correct = y == pred
    per_subject = [correct[subjects == s].mean() for s in np.unique(subjects)]
    return dict(acc=float(correct.mean()), ba=float((cm.diagonal() / cm.sum(1)).mean()),
                f1=float((2 * cm.diagonal() / (cm.sum(1) + cm.sum(0))).mean()),
                left_recall=float(cm[0,0]/cm[0].sum()), right_recall=float(cm[1,1]/cm[1].sum()),
                subject_acc=float(np.mean(per_subject)), cm=cm.tolist())


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16,
                          enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported())


@torch.no_grad()
def predict(net, x, batch, mirror=None):
    net.eval()
    with autocast(x.device):
        results = []
        for inputs in x.split(batch):
            logits = net(inputs).float()
            if mirror is not None:
                opposite = net(inputs.index_select(1, mirror)).float().flip(-1)
                logits = torch.logaddexp(logits.log_softmax(-1), opposite.log_softmax(-1)) - np.log(2.)
            results.append(logits)
        return torch.cat(results)


def write_results(out, logits, y, subjects, records):
    out.mkdir(parents=True, exist_ok=True)
    pred = logits.argmax(1).numpy()
    scores = metrics(y, pred, subjects)
    scores['recall_gap'] = abs(scores['left_recall'] - scores['right_recall'])
    with (out / 'predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['record', 'label', 'prediction', 'p_right', 'subject', 'trial_index'])
        counts = Counter()
        probabilities = logits.softmax(1)[:, 1].numpy()
        for record, label, decision, probability, subject in zip(records, y, pred, probabilities, subjects):
            writer.writerow([record, label, decision, probability, subject, counts[record]])
            counts[record] += 1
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


def evaluate_test(model, trials, device, batch, out, mirror=None):
    x, y, subjects, split, records, _ = trials
    test = split == 'test'
    logits = predict(model, torch.from_numpy(x[test]).to(device), batch, mirror).cpu()
    return write_results(out, logits, y[test], subjects[test], records[test])


def evaluate_openbmi(model, stats, root, device, batch, out, mode, normalization, mirror_tta=False, ea=False):
    mirror = None
    logits, labels, subjects, records = [], [], [], []
    layout = None
    for x, y, subj, rec, shared in openbmi_trials(root, stats, mode, normalization):
        if layout is None:
            layout = shared
            model.use_shared_channels(shared)
            if mirror_tta:
                names = [stats['channels'][index] for index in shared]
                mirror = torch.tensor(mirror_indices(names), device=device)
            print(f'OpenBMI: {len(shared)} shared EEG channels')
        elif layout != shared:
            raise ValueError(f'Inconsistent OpenBMI layout in {rec}')
        if ea:
            x = euclidean_align(x)
        logits.append(predict(model, torch.from_numpy(x).to(device), batch, mirror).cpu())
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
        if config != resolve_preprocessing(mode, saved['domains']['motor']):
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
    parser.add_argument('--mirror-tta', action='store_true', help='Average original and label-reversed mirror probabilities')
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
    suffix = '_mirror_tta' if args.mirror_tta else ''
    out = args.out_dir or args.checkpoint.parent / f'{args.checkpoint.stem}_{args.dataset}{suffix}'
    ea = saved.get('ea', False)
    print(f'Mirror TTA: {args.mirror_tta}, recording EA: {ea}')
    if args.dataset == 'openbmi':
        evaluate_openbmi(model, stats, args.data_dir or OPENBMI, device, args.batch_size, out, mode, norm, args.mirror_tta, ea)
    else:
        trials = load_trials(args.data_dir or DATA, args.cache, stats, mode, norm)
        if ea:
            trials = (align_records(trials[0], trials[4]), *trials[1:])
        mirror = torch.tensor(mirror_indices(stats['channels']), device=device) if args.mirror_tta else None
        evaluate_test(model, trials, device, args.batch_size, out, mirror)
    metadata = dict(checkpoint=str(args.checkpoint.resolve()), ea=ea, mirror_tta=args.mirror_tta,
                    dataset=args.dataset, classes=['left', 'right'])
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
