"""Fine-tune TopoScale-EEG for 5-class sleep staging on Sleep-EDF.

Typical workflow::

    python sleep_dataset.py --cache-dir cache
    python sleep_train.py --cache-dir cache --variant attn --epochs 30

The encoder is initialized from ``backbone/best_encoder.pt`` by default. Use
``--no-pretrained`` for the from-scratch SL-01 baseline and ``--strategy probe``
for the frozen linear probe (SL-02). Model selection uses validation macro F1;
the test split is touched only once, after the best checkpoint is restored.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from sleep_dataset import (  # noqa: E402
    CLASS_NAMES, SleepEDFDataset, class_counts, load_manifest, load_stats,
)
from sleep_evaluate import (  # noqa: E402
    collect_predictions, make_eval_loader, save_evaluation_outputs,
    summarize_predictions,
)
from sleep_model import build_classifier, classifier_kwargs  # noqa: E402

HISTORY_FIELDS = (
    "epoch", "train_loss", "val_accuracy", "val_macro_f1",
    "val_macro_f1_all_classes", "val_kappa", "val_weighted_f1", "seconds",
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    """Class-weighted focal cross-entropy (gamma=0 reduces to weighted CE)."""

    def __init__(self, weight=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, target):
        ce = F.cross_entropy(
            logits, target, weight=self.weight, reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def class_weights(entries, power=0.5, device="cpu"):
    counts = class_counts(entries, "train")
    values = np.array([max(counts[name], 1) for name in CLASS_NAMES], dtype=np.float64)
    weights = (values.sum() / (len(values) * values)) ** power
    weights = np.clip(weights, 0.1, 10.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def set_trainable(model, strategy):
    """probe=frozen encoder, partial=last 2 blocks + output norm, full=all."""
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
    if strategy == "full":
        for parameter in model.encoder.parameters():
            parameter.requires_grad = True
    elif strategy == "partial":
        for block in list(model.encoder.blocks)[-2:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for parameter in model.encoder.output.parameters():
            parameter.requires_grad = True
    elif strategy != "probe":
        raise ValueError(f"unknown strategy: {strategy}")
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def make_optimizer(model, args):
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [
        p for p in model.parameters()
        if id(p) not in encoder_ids and p.requires_grad
    ]
    groups = []
    if encoder_params:
        groups.append({"params": encoder_params, "lr": args.encoder_lr})
    if head_params:
        groups.append({"params": head_params, "lr": args.head_lr})
    if not groups:
        raise RuntimeError("no trainable parameters")
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    use_amp, grad_clip, max_steps=None):
    model.train()
    total_loss, seen, steps = 0.0, 0, 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(xb)
            loss = criterion(logits, yb)
        scaler.scale(loss).backward()
        if grad_clip and grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip,
            )
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.item()) * xb.size(0)
        seen += xb.size(0)
        steps += 1
        if max_steps is not None and steps >= max_steps:
            break
    return total_loss / max(seen, 1)


def _history_row(epoch, loss, metrics, seconds):
    return {
        "epoch": epoch,
        "train_loss": loss,
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "val_macro_f1_all_classes": metrics["macro_f1_all_classes"],
        "val_kappa": metrics["kappa"],
        "val_weighted_f1": metrics["weighted_f1"],
        "seconds": seconds,
    }


def _write_history(path, history):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Train TopoScale-EEG for sleep staging")
    parser.add_argument("--cache-dir", default=str(_HERE / "cache"))
    parser.add_argument("--out-dir", default=str(_HERE / "runs" / "sleep"))
    parser.add_argument("--pretrained", default=str(_HERE.parent / "backbone" / "best_encoder.pt"))
    parser.add_argument("--no-pretrained", action="store_true",
                        help="random encoder initialization (scratch baseline)")
    parser.add_argument("--variant", default="base", choices=["base", "attn", "gru"])
    parser.add_argument("--strategy", default="full", choices=["probe", "partial", "full"])
    parser.add_argument("--loss", default="ce", choices=["ce", "focal"])
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden", type=int, default=64, help="BiGRU hidden size (gru)")
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None,
                        help="debug/smoke only: stop an epoch after N optimizer steps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    set_seed(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    use_amp = device.type == "cuda" and not args.no_amp

    pretrained = None
    if not args.no_pretrained:
        pretrained = str(Path(args.pretrained).resolve())
        if not Path(pretrained).is_file():
            parser.error(
                f"pretrained encoder not found: {pretrained}. Download "
                "backbone/best_encoder.pt or pass --no-pretrained."
            )
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = load_manifest(cache_dir)
    meta = load_stats(cache_dir)
    stats = meta["normalization"]
    if not any(e["split"] == "train" for e in entries):
        raise RuntimeError("no training records in the cache")
    if not any(e["split"] == "val" for e in entries):
        raise RuntimeError("no validation records in the cache")
    if not any(e["split"] == "test" for e in entries):
        raise RuntimeError("no test records in the cache")

    print(f"device: {device}  amp: {use_amp}  seed: {args.seed}")
    print(f"cache: {cache_dir}")
    print(f"pretrained: {pretrained or 'NONE (from scratch)'}")
    print("normalization: median=%.4f uV, IQR=%.4f uV"
          % (stats["median_uV"], stats["iqr_uV"]))

    train_dataset = SleepEDFDataset(cache_dir, split="train", stats=stats)
    val_dataset, val_loader = make_eval_loader(
        cache_dir, "val", stats, args.batch_size, args.workers,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda",
        generator=generator, drop_last=False,
    )
    print("train windows: %d | val windows: %d"
          % (len(train_dataset), len(val_dataset)))

    model_kwargs = classifier_kwargs(
        args.variant, dropout=args.dropout, num_classes=len(CLASS_NAMES),
        hidden=args.hidden,
    )
    model = build_classifier(
        args.variant, pretrained_path=pretrained, **model_kwargs,
    ).to(device)
    set_trainable(model, args.strategy)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print("variant=%s strategy=%s  trainable=%d/%d (%.1f%%)"
          % (args.variant, args.strategy, trainable, total, 100.0 * trainable / total))

    weights = None
    if not args.no_class_weight:
        weights = class_weights(entries, power=args.class_weight_power, device=device)
        print("class weights: " + ", ".join(
            f"{name}={value:.3f}" for name, value in zip(CLASS_NAMES, weights.tolist())
        ))
    if args.loss == "focal":
        criterion = FocalLoss(weight=weights, gamma=args.focal_gamma,
                              label_smoothing=args.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    optimizer = make_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_path = out_dir / "best_model.pt"
    best_score = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    print("-" * 98)

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            use_amp, args.grad_clip, args.max_steps_per_epoch,
        )
        scheduler.step()

        y_val, pred_val, _ = collect_predictions(
            model, val_loader, device, fetch_probabilities=False,
        )
        val_metrics = summarize_predictions(y_val, pred_val)
        elapsed = time.time() - started
        row = _history_row(epoch, train_loss, val_metrics, elapsed)
        history.append(row)
        print(
            f"epoch {epoch:03d}/{args.epochs:03d}  loss={train_loss:.4f}  "
            f"val_acc={val_metrics['accuracy']:.4f}  "
            f"val_macroF1={val_metrics['macro_f1']:.4f}  "
            f"val_kappa={val_metrics['kappa']:.4f}  ({elapsed:.1f}s)",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_score + 1e-6:
            best_score = val_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "state_dict": model.state_dict(),
                "variant": args.variant,
                "model_kwargs": model_kwargs,
                "normalization": stats,
                "class_names": list(CLASS_NAMES),
                "epoch": epoch,
                "val_metrics": val_metrics,
                "pretrained": pretrained,
                "train_args": {k: v for k, v in vars(args).items()},
            }
            tmp_path = best_path.with_suffix(".tmp")
            torch.save(checkpoint, tmp_path)
            tmp_path.replace(best_path)
            print(f"  saved best_model.pt (val_macroF1={best_score:.4f})", flush=True)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"early stopping: no val improvement for {args.patience} epochs")
                break

    _write_history(out_dir / "history.csv", history)

    # Restore the best validation checkpoint, then evaluate the held-out test
    # subjects exactly once.
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["state_dict"], strict=True)
    test_dataset, test_loader = make_eval_loader(
        cache_dir, "test", stats, args.batch_size, args.workers,
    )
    y_test, pred_test, prob_test = collect_predictions(
        model, test_loader, device, fetch_probabilities=True,
    )
    test_payload, test_json, test_csv, test_fig = save_evaluation_outputs(
        out_dir, test_dataset, y_test, pred_test, prob_test,
        prefix="test", title=f"Sleep staging ({args.variant})",
    )

    split_summary = {
        split: {
            "subjects": len({e["subject"] for e in entries if e["split"] == split}),
            "nights": sum(e["split"] == split for e in entries),
            "windows": sum(e["n_windows"] for e in entries if e["split"] == split),
        }
        for split in ("train", "val", "test")
    }
    report = {
        "args": {key: str(value) if isinstance(value, Path) else value
                 for key, value in vars(args).items()},
        "pretrained": pretrained,
        "trainable_params": trainable,
        "total_params": total,
        "best_epoch": best_epoch,
        "best_val": best["val_metrics"],
        "test": test_payload,
        "data": {
            "cache_dir": str(cache_dir),
            "normalization": stats,
            "splits": split_summary,
            "class_counts": meta.get("class_counts"),
        },
        "history": history,
        "artifacts": {
            "checkpoint": str(best_path),
            "test_metrics": str(test_json),
            "test_predictions": str(test_csv),
            "test_confusion": str(test_fig) if test_fig else None,
        },
    }
    report_path = out_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print("\n=== HELD-OUT TEST (best validation checkpoint) ===")
    print("best epoch: %d  best val macroF1: %.4f" % (best_epoch, best_score))
    print("accuracy=%.4f  macroF1=%.4f  macroF1(all)=%.4f  kappa=%.4f"
          % (test_payload["accuracy"], test_payload["macro_f1"],
             test_payload["macro_f1_all_classes"], test_payload["kappa"]))
    print("confusion (rows=true, cols=pred) W,N1,N2,N3,REM:")
    for row in test_payload["confusion"]:
        print("  " + " ".join(f"{value:5d}" for value in row))
    print("\nartifacts:")
    print(f"  checkpoint -> {best_path}")
    print(f"  report     -> {report_path}")
    print(f"  history    -> {out_dir / 'history.csv'}")
    print(f"  test json  -> {test_json}")


if __name__ == "__main__":
    main()
