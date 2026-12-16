"""Fine-tune TopoScale-EEG on left (0) vs right (1) hand imagery using CUDA."""
import argparse
import shutil
import sys
from datetime import datetime
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mi_dataset import ARTIFACTS, DATA, DEFAULT_WEIGHTS, INPUT_MODES, load_trials
from mi_evaluate import autocast, evaluate_test, metrics, predict
from mi_model import MIClassifier, load_pretrained, restore_model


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
    parser.add_argument('--modes', '--mode', type=int, choices=range(1, 7), nargs='+', default=[6],
                        help='1 scratch, 2 frozen, 3-6 fine-tuning (default: 6 with coordinates)')
    parser.add_argument('--strategy', choices=['full', 'partial'], default='full',
                        help='MI-03 to MI-06: full encoder or last two blocks and output norm')
    parser.add_argument('--scratch-control', action='store_true',
                        help='Also fit the validation winner from scratch, using the same head')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('--epochs and --batch-size must be positive')
    if len(set(args.modes)) != len(args.modes):
        parser.error('Duplicate modes')
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        parser.error('Training requires CUDA. Check your PyTorch environment and visible GPUs.')
    if device.index is not None and device.index >= torch.cuda.device_count():
        parser.error(f'{device} is unavailable, visible GPU count: {torch.cuda.device_count()}')
    torch.cuda.set_device(device.index if device.index is not None else 0)
    args.device = torch.device('cuda', torch.cuda.current_device())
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


def fit(mode, ckpt, train, yt, val, yv, subjects, args, preprocess_meta, control=False):
    torch.manual_seed(2026)
    device, batch = args.device, args.batch_size
    tag = f'MI-0{mode}' + ('-scratch' if control else '')
    scratch = mode == 1 or control
    strategy = 'probe' if mode == 2 else ('full' if scratch else args.strategy)
    model = MIClassifier(mode=mode, checkpoint=ckpt, scratch=scratch,
                         window_samples=preprocess_meta['preprocess']['window_samples']).to(device)
    configure_encoder(model, strategy)
    print(f'{tag}: scratch={scratch}, strategy={strategy}, coordinates={model.coords is not None}')
    groups = [dict(params=model.head.parameters(), lr=1e-3)]
    net = model
    if mode == 2:
        model.eval()
        with torch.no_grad(), autocast(device):
            train, val = [torch.cat([model.features(z).float() for z in a.split(batch)])
                          for a in (train, val)]
        net = model.head
    else:
        params = [p for p in model.encoder.parameters() if p.requires_grad]
        groups.append(dict(params=params, lr=3e-4 if scratch else 1e-5))
    opt = torch.optim.AdamW(groups, weight_decay=.01)
    gen = torch.Generator(device=device).manual_seed(2026)
    chosen = None
    target = yv.cpu().numpy()
    with (args.out_dir / f'{tag}.jsonl').open('w') as log:
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            net.train()
            total = torch.zeros((), device=device)
            for ids in torch.randperm(len(yt), generator=gen, device=device).split(batch):
                opt.zero_grad(set_to_none=True)
                with autocast(device):
                    loss = F.cross_entropy(net(train[ids]), yt[ids])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                total += loss.detach() * len(ids)
            logits = predict(net, val, batch)
            vloss = F.cross_entropy(logits, yv).item()
            scores = metrics(target, logits.argmax(1).cpu().numpy(), subjects)
            row = dict(mode=mode, strategy=strategy, scratch=scratch, epoch=epoch, loss=total.item()/len(yt), val_loss=vloss, **scores)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(f"{tag} {epoch}/{args.epochs} loss={row['loss']:.5f} val_loss={vloss:.5f} "
                  f"val_ba={row['ba']:.4f} ({time.monotonic()-start:.1f}s)", flush=True)
            if chosen is None or rank(row) > rank(chosen):
                chosen = row
                torch.save(dict(model=model.state_dict(), mode=mode, model_args=ckpt['model_args'],
                                domains=ckpt['domains'], validation=row, classes=['left', 'right'],
                                preprocessing=preprocess_meta,
                                pretrained=str(args.pretrained) if not scratch else None),
                           args.out_dir / f'{tag}.pt')
            if epoch >= 6 and epoch - chosen['epoch'] >= 4:
                break
    return chosen


def rank(row):
    return row['ba'], -row['val_loss']


def main():
    args = parse_args()
    device, out = args.device, args.out_dir
    ckpt = load_pretrained(args.pretrained)
    stats = ckpt['domains']['motor']
    print(f'{device} {torch.cuda.get_device_name(device)}, BF16={torch.cuda.is_bf16_supported()}')
    print(f"Checkpoint: {args.pretrained} (epoch {ckpt['epoch']})")
    print(f'Output: {out}')
    trials = load_trials(args.data_dir, args.cache, stats, args.input_mode)
    x, y, s, g, _, preprocess_meta = trials
    preprocess_meta['requested'] = args.input_mode
    print('Downstream input:', json.dumps(preprocess_meta))
    tr, va = g == 'train', g == 'val'
    out.mkdir(parents=True, exist_ok=True)
    tensors = [torch.from_numpy(a).to(device) for a in (x[tr], y[tr], x[va], y[va])]
    rows = [fit(i, ckpt, *tensors, s[va], args, preprocess_meta) for i in args.modes]
    winner = max(rows, key=rank)['mode']
    print(f'Validation winner: MI-0{winner}')
    best_path = out / 'best_mi_model.pt'
    shutil.copyfile(out / f'MI-0{winner}.pt', best_path)
    summary = dict(winner=winner, validation=rows, preprocessing=preprocess_meta,
                   checkpoint=str(args.pretrained),
                   encoder_epoch=ckpt['epoch'], device=str(device), batch_size=args.batch_size,
                   epochs=args.epochs, seed=2026)
    if args.scratch_control and winner != 1:
        summary['scratch_validation'] = fit(winner, ckpt, *tensors, s[va], args, preprocess_meta, control=True)
    del tensors

    # Test only after all selection and any matched control training are complete.
    def test(path, folder):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        model = restore_model(saved).to(device)
        return evaluate_test(model, trials, device, args.batch_size, out / folder)

    summary['test'] = test(best_path, 'test')
    if 'scratch_validation' in summary:
        summary['scratch_test'] = test(out / f'MI-0{winner}-scratch.pt', 'scratch_test')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
