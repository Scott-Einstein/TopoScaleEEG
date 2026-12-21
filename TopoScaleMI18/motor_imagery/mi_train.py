"""Fine-tune TopoScale-EEG on left (0) vs right (1) hand imagery with V3.1 heads."""
import argparse
import math
import shutil
import sys
from datetime import datetime
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mi_dataset import ARTIFACTS, DATA, DEFAULT_WEIGHTS, INPUT_MODES, align_records, load_trials, mirror_indices, stratified_subset
from mi_evaluate import autocast, evaluate_test, metrics, predict
from mi_model import TRAIN_MODES, MIClassifier, load_pretrained, restore_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pretrained', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--cache', type=Path,
                        help='Mode-specific cache override. Default is selected from the resolved mode')
    parser.add_argument('--input-mode', choices=INPUT_MODES, default='auto',
                        help='auto follows the checkpoint, broadband is 4 s wideband, mi is 2 s at 8-30 Hz')
    parser.add_argument('--out-dir', type=Path, help='New or empty directory for this run')
    parser.add_argument('--device', default='cuda:0', help='Visible CUDA device, e.g. cuda:1')
    parser.add_argument('--modes', '--mode', type=int, choices=TRAIN_MODES, nargs='+', default=[6],
                        help='1-6 original, 7 statistics, 8 band fusion, 9 temporal, 10 mirror augmentation, 11 mirror JS, 12 frozen ROI, 13 partial temporal + band fusion, 14 staged, 15 gated, 17 covariance')
    parser.add_argument('--strategy', choices=['full', 'partial'], default='full',
                        help='Encoder tuning. MI-02/12 are frozen and MI-13 uses partial tuning.')
    parser.add_argument('--scratch-control', action='store_true',
                        help='Also fit the validation winner from scratch, using the same head')
    parser.add_argument('--epochs', type=int, help='Default 50 with MI-14, otherwise 12')
    parser.add_argument('--ea', action='store_true', help='Transductive Euclidean alignment per recording')
    parser.add_argument('--l2sp', type=float, default=0., help='Penalty coefficient on squared encoder displacement')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--mirror-prob', type=float, default=.5, help='MI-10 mirror and label flip probability')
    parser.add_argument('--mirror-weight', type=float, default=.1, help='MI-11 JS consistency coefficient')
    parser.add_argument('--head-lr', type=float, help='Default 5e-4 for staged MI-14, 1e-3 otherwise')
    parser.add_argument('--encoder-lr', type=float, default=1e-5)
    parser.add_argument('--scratch-lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=.01)
    parser.add_argument('--label-smoothing', type=float, default=0.)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--label-fraction', type=float, default=1., help='Per subject and class, training only')
    parser.add_argument('--scratch-all', action='store_true', help='Run a separate random baseline for each head')
    args = parser.parse_args()
    if not 0 < args.label_fraction <= 1:
        parser.error('Use --label-fraction in (0, 1]')
    if not 0 <= args.mirror_prob <= 1 or not 0 <= args.label_smoothing < 1:
        parser.error('Invalid mirror probability or smoothing')
    if args.epochs is None:
        args.epochs = 50 if 14 in args.modes else 12
    if args.l2sp < 0 or not math.isfinite(args.l2sp):
        parser.error('--l2sp must be nonnegative and finite')
    if min(args.encoder_lr, args.scratch_lr) <= 0 or (args.head_lr is not None and args.head_lr <= 0) or args.patience < 1:
        parser.error('Learning rates and patience must be positive')
    if min(args.weight_decay, args.mirror_weight) < 0:
        parser.error('Regularization weights must be nonnegative')
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('--epochs and --batch-size must be positive')
    if len(set(args.modes)) != len(args.modes):
        parser.error('Duplicate modes')
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count()):
            parser.error(f'{device} is unavailable, visible GPU count: {torch.cuda.device_count()}')
        torch.cuda.set_device(device.index or 0)
        device = torch.device('cuda', torch.cuda.current_device())
    elif device.type != 'cpu':
        parser.error('Choose cpu or cuda')
    args.device = device
    args.pretrained = args.pretrained.resolve()
    if args.out_dir is None:
        tag = f'{args.pretrained.parent.name}_{args.pretrained.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}'
        args.out_dir = ARTIFACTS / 'runs' / tag
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f'Output directory is not empty: {args.out_dir}')
    return args


def configure_encoder(model, strategy):
    if strategy == 'partial':
        model.encoder.requires_grad_(False)
        model.encoder.blocks[-2:].requires_grad_(True)
        model.encoder.output.requires_grad_(True)
    elif strategy == 'probe':
        model.encoder.requires_grad_(False)


def set_stage(model, epoch):
    encoder = model.encoder
    encoder.requires_grad_(False).eval()
    if epoch <= 10:
        return 'head', 0.
    if epoch <= 35:
        count = 1 if epoch <= 20 else 2
        encoder.blocks[-count:].requires_grad_(True).train()
        encoder.output.requires_grad_(True).train()
        return f'last_{count}', 5e-6 if count == 1 else 3e-6
    encoder.requires_grad_(True).train()
    return 'full', 1e-6


def classification_loss(net, inputs, targets, mode, order, args, generator):
    smoothing = args.label_smoothing
    if mode == 10:
        selected = torch.rand(targets.size(0), device=inputs.device, generator=generator) < args.mirror_prob
        inputs = torch.where(selected[:, None, None], inputs.index_select(1, order), inputs)
        targets = torch.where(selected, 1-targets, targets)
    logits = net(inputs).float()
    supervised = F.cross_entropy(logits, targets, label_smoothing=smoothing)
    if mode != 11 or not args.mirror_weight:
        return supervised
    reflected = net(inputs.index_select(1, order)).float().flip(-1)
    original_log = logits.log_softmax(-1)
    reflected_log = reflected.log_softmax(-1)
    midpoint = torch.logaddexp(original_log, reflected_log) - 0.6931471805599453
    divergence = (original_log.exp() * (original_log-midpoint)
                  + reflected_log.exp() * (reflected_log-midpoint)).sum(-1).mean() / 2
    return supervised + args.mirror_weight * divergence


def fit(mode, ckpt, train, yt, val, yv, subjects, args, preprocess_meta, control=False):
    torch.manual_seed(args.seed)
    device, batch = args.device, args.batch_size
    tag = f'MI-{mode:02d}' + ('-scratch' if control else '')
    scratch = mode == 1 or control
    strategy = 'full' if scratch else args.strategy
    if mode in (2, 12):
        strategy = 'probe'
    elif mode == 13 and not scratch:
        strategy = 'partial'
    elif mode == 14 and not scratch:
        strategy = 'staged'
    order = None
    if mode in (10, 11):
        order = torch.tensor(mirror_indices(ckpt['domains']['motor']['channels']), device=device)
    model = MIClassifier(mode=mode, checkpoint=ckpt, scratch=scratch,
                         window_samples=preprocess_meta['preprocess']['window_samples']).to(device)
    configure_encoder(model, strategy)
    print(f'{tag}: scratch={scratch}, strategy={strategy}, coordinates={model.coords is not None}')
    head_lr = args.head_lr or (5e-4 if strategy == 'staged' else 1e-3)
    groups = [dict(params=model.head.parameters(), lr=head_lr)]
    strength = args.l2sp if not scratch and strategy != 'probe' else 0.
    reference = [(param, param.detach().clone()) for param in model.encoder.parameters()
                 if strength and param.requires_grad]
    net = model
    if strategy == 'probe':
        model.eval()
        with torch.no_grad(), autocast(device):
            train, val = [torch.cat([model.features(z).float() for z in a.split(batch)])
                          for a in (train, val)]
        net = model.head
    else:
        params = [p for p in model.encoder.parameters() if p.requires_grad]
        groups.append(dict(params=params, lr=args.scratch_lr if scratch else args.encoder_lr))
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    mirror_gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    chosen = None
    target = yv.cpu().numpy()
    with (args.out_dir / f'{tag}.jsonl').open('w') as log:
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            net.train()
            stage = strategy
            if strategy == 'staged':
                stage, opt.param_groups[1]['lr'] = set_stage(model, epoch)
            total = torch.zeros((), device=device)
            for ids in torch.randperm(len(yt), generator=gen, device=device).split(batch):
                opt.zero_grad(set_to_none=True)
                with autocast(device):
                    loss = classification_loss(net, train[ids], yt[ids], mode, order, args, mirror_gen)
                if reference and stage != 'head':
                    penalty = sum((param - initial).square().sum() for param, initial in reference
                                  if param.requires_grad)
                    loss = loss + .5 * strength * penalty
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                total += loss.detach() * len(ids)
            logits = predict(net, val, batch)
            vloss = F.cross_entropy(logits, yv).item()
            scores = metrics(target, logits.argmax(1).cpu().numpy(), subjects)
            row = dict(mode=mode, strategy=strategy, stage=stage, head_lr=head_lr,
                       encoder_lr=opt.param_groups[1]['lr'] if len(opt.param_groups) > 1 else 0.,
                       l2sp=strength, ea=args.ea, scratch=scratch, epoch=epoch,
                       loss=total.item()/len(yt), val_loss=vloss, **scores)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(f"{tag} {epoch}/{args.epochs} stage={stage} loss={row['loss']:.5f} val_loss={vloss:.5f} "
                  f"val_ba={row['ba']:.4f} ({time.monotonic()-start:.1f}s)", flush=True)
            if chosen is None or rank(row) > rank(chosen):
                chosen = row
                torch.save(dict(model=model.state_dict(), mode=mode, model_args=ckpt['model_args'],
                                domains=ckpt['domains'], validation=row, classes=['left', 'right'],
                                preprocessing=preprocess_meta, ea=args.ea,
                                pretrained=str(args.pretrained) if not scratch else None),
                           args.out_dir / f'{tag}.pt')
            earliest = 35 + args.patience if strategy == 'staged' else 6
            if epoch >= earliest and epoch - chosen['epoch'] >= args.patience:
                break
    return chosen


def rank(row):
    return row['ba'], -row['val_loss']


def main():
    args = parse_args()
    device, out = args.device, args.out_dir
    ckpt = load_pretrained(args.pretrained)
    stats = ckpt['domains']['motor']
    if device.type == 'cuda':
        print(f'{device} {torch.cuda.get_device_name(device)}, BF16={torch.cuda.is_bf16_supported()}')
    else:
        print('CPU FP32')
    print(f"Checkpoint: {args.pretrained} (epoch {ckpt['epoch']})")
    print(f'Output: {out}')
    trials = load_trials(args.data_dir, args.cache, stats, args.input_mode)
    x, y, s, g, records, preprocess_meta = trials
    if args.ea:
        print('Transductive EA per recording is enabled')
        x = align_records(x, records)
        trials = (x, y, s, g, records, preprocess_meta)
    preprocess_meta['requested'] = args.input_mode
    print('Downstream input:', json.dumps(preprocess_meta))
    tr, va = g == 'train', g == 'val'
    tr = stratified_subset(y, s, tr, args.label_fraction, args.seed)
    print(f'Using {int(tr.sum())} training trials')
    out.mkdir(parents=True, exist_ok=True)
    tensors = [torch.from_numpy(a).to(device) for a in (x[tr], y[tr], x[va], y[va])]
    rows = [fit(i, ckpt, *tensors, s[va], args, preprocess_meta) for i in args.modes]
    winner = max(rows, key=rank)['mode']
    print(f'Validation winner: MI-{winner:02d}')
    best_path = out / 'best_mi_model.pt'
    shutil.copyfile(out / f'MI-{winner:02d}.pt', best_path)
    summary = dict(winner=winner, validation=rows, preprocessing=preprocess_meta,
                   checkpoint=str(args.pretrained),
                   encoder_epoch=ckpt['epoch'], training_trials=int(tr.sum()), device=str(device), batch_size=args.batch_size,
                   epochs=args.epochs, seed=args.seed, options=json.loads(json.dumps(vars(args), default=str)))
    if args.scratch_all:
        summary['scratch_controls'] = [fit(mode, ckpt, *tensors, s[va], args, preprocess_meta, control=True)
                                       for mode in args.modes if mode != 1]
        if winner != 1:
            summary['scratch_validation'] = next(row for row in summary['scratch_controls'] if row['mode']==winner)
    elif args.scratch_control and winner != 1:
        summary['scratch_validation'] = fit(winner, ckpt, *tensors, s[va], args, preprocess_meta, control=True)
    del tensors

    # Test only after all selection and any matched control training are complete.
    def test(path, folder):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        model = restore_model(saved).to(device)
        return evaluate_test(model, trials, device, args.batch_size, out / folder)

    summary['test'] = test(best_path, 'test')
    if 'scratch_validation' in summary:
        summary['scratch_test'] = test(out / f'MI-{winner:02d}-scratch.pt', 'scratch_test')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
