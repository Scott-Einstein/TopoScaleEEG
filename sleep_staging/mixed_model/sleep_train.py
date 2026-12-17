"""Train a K=9 multi-window sleep-staging model on top of the mixed encoder.

Two-stage recipe for the TopoScale-EEG encoder initialized from the
mixed-domain checkpoint ``backbone/best_mixed_model.pt``:

1. Freeze the encoder and cache one 128-d feature per 30 s window for every
   split. These features are reused across sequence-head runs.
2. Build centered K-window sequences (K=9 by default) with edge replication
   inside each contiguous night segment, then train a BiGRU sequence head
   that predicts the center window. Missing M/? windows and night boundaries
   break chains, so context never crosses different recordings.

The K-window input is ``[B, K, 128]``; the target is the center label. The
mixed-domain checkpoint is stored at ``backbone/best_mixed_model.pt``; only its
encoder weights are transferred, while the 2-class motor head is discarded and
replaced by the sleep sequence head. Use ``--feature-dir`` to point at a
different feature cache.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from sleep_dataset import (  # noqa: E402
    CLASS_NAMES, SleepEDFDataset, build_chain_breaks, build_context_indices,
    load_manifest, load_sequence_feature_dataset, load_stats, resolve_data_root,
)
from sleep_evaluate import (  # noqa: E402
    collect_predictions, save_evaluation_outputs, summarize_predictions,
)
from sleep_model import (  # noqa: E402
    build_sequence_classifier, load_encoder,
)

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


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_split_features(cache_dir, split, extractor, device, batch_size,
                           workers, stats):
    """Run the frozen encoder on all windows of one split."""
    dataset = SleepEDFDataset(cache_dir, split=split, stats=stats)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    extractor.eval()
    features, labels = [], []
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            features.append(extractor(xb).float().cpu().numpy())
            labels.append(yb.numpy())
    return (
        np.concatenate(features, axis=0).astype(np.float32),
        np.concatenate(labels, axis=0).astype(np.int64),
    )


def build_or_load_features(args, device, stats, encoder_path, encoder_sha):
    """Create/reuse the per-split encoder feature and K-window index cache."""
    context = int(args.context)
    if context < 1 or context % 2 == 0:
        raise ValueError("--context must be a positive odd integer")
    if args.feature_dir:
        feature_dir = Path(args.feature_dir)
    else:
        feature_dir = _HERE / "features" / f"{encoder_sha[:12]}_k{context}"
    meta_path = feature_dir / "feature_meta.json"

    def cache_ok(meta):
        return (
            meta.get("encoder_sha256") == encoder_sha
            and int(meta.get("context", -1)) == context
            and np.isclose(meta.get("normalization", {}).get("median_uV", np.nan),
                           stats["median_uV"])
            and np.isclose(meta.get("normalization", {}).get("iqr_uV", np.nan),
                           stats["iqr_uV"])
        )

    if meta_path.is_file() and not args.recompute_features:
        with open(meta_path, encoding="utf-8") as handle:
            meta = json.load(handle)
        if not cache_ok(meta):
            raise RuntimeError(
                f"feature cache at {feature_dir} was built for a different "
                "encoder/context/normalization. Use --recompute-features or a "
                "new --feature-dir."
            )
        print(f"reuse feature cache: {feature_dir}")
        return feature_dir, meta

    feature_dir.mkdir(parents=True, exist_ok=True)
    data_root = resolve_data_root(args.data_root)
    print("building contiguous chains and feature cache ...")
    breaks, n_gaps = build_chain_breaks(args.cache_dir, data_root)
    extractor_encoder = load_encoder(encoder_path)
    extractor_encoder.to(device)
    extractor = load_feature_extractor_from_encoder(extractor_encoder)
    extractor.to(device)

    split_sizes = {}
    for split in ("train", "val", "test"):
        features, labels = extract_split_features(
            args.cache_dir, split, extractor, device, args.feature_batch_size,
            args.feature_workers, stats,
        )
        entities = [e for e in load_manifest(args.cache_dir) if e["split"] == split]
        expected = sum(e["n_windows"] for e in entities)
        if len(labels) != expected:
            raise RuntimeError(f"{split}: got {len(labels)} windows, expected {expected}")
        np.save(feature_dir / f"features_{split}.npy", features)
        np.save(feature_dir / f"labels_{split}.npy", labels)
        context_indices = build_context_indices(
            args.cache_dir, split, breaks, context=context,
        )
        np.save(feature_dir / f"context_{split}.npy", context_indices)
        split_sizes[split] = int(len(labels))
        print(f"  {split}: {len(labels)} windows, features {features.shape}")

    meta = {
        "encoder_path": str(Path(encoder_path).resolve()),
        "encoder_sha256": encoder_sha,
        "encoder_model_args": load_encoder_metadata(encoder_path),
        "context": context,
        "feature_dim": int(features.shape[1]),
        "normalization": stats,
        "data_root": str(data_root),
        "n_chain_gaps": int(n_gaps),
        "splits": split_sizes,
    }
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    return feature_dir, meta


def load_encoder_metadata(path):
    """Read model_args/epoch/domain metadata from the checkpoint."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    domains = checkpoint.get("domains") or {}
    sleep_domain = dict(domains.get("sleep") or {})
    # New encoders may store coordinate tensors in domains["sleep"]; metadata
    # only needs JSON-serializable provenance fields.
    sleep_domain.pop("coords", None)
    source = "encoder"
    if "model" in checkpoint and "encoder" not in checkpoint:
        marker = f"{path} {checkpoint.get('pretrained', '')}".lower()
        source = "mixed" if "mixed" in marker else "motor"
    return {
        "source": source,
        "classes": checkpoint.get("classes"),
        "pretrained": checkpoint.get("pretrained"),
        "validation": checkpoint.get("validation"),
        "model_args": checkpoint.get("model_args"),
        "epoch": checkpoint.get("epoch"),
        "score": checkpoint.get("score"),
        "sleep_domain": sleep_domain,
        "domains": {
            name: {
                key: value for key, value in (domain or {}).items()
                if key not in ("coords", "channels")
            }
            for name, domain in domains.items()
        },
    }


def load_feature_extractor_from_encoder(encoder):
    from sleep_model import WindowFeatureExtractor

    return WindowFeatureExtractor(encoder)


def class_weights_from_labels(labels, power=0.5, device="cpu"):
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=len(CLASS_NAMES))
    values = np.maximum(counts, 1).astype(np.float64)
    weights = (values.sum() / (len(values) * values)) ** power
    weights = np.clip(weights, 0.1, 10.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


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


def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    use_amp, grad_clip):
    model.train()
    total_loss, seen = 0.0, 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            loss = criterion(model(xb), yb)
        scaler.scale(loss).backward()
        if grad_clip and grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.item()) * xb.size(0)
        seen += xb.size(0)
    return total_loss / max(seen, 1)


def materialized_loader(dataset, batch_size, shuffle, device, generator=None):
    """Copy one split's context windows into RAM for fast DataLoader access.

    A 9-window training split is only ~640 MB of float32 features; avoiding
    per-sample memmap gathers makes sequence-head epochs repeatedly fast.
    """
    features = np.asarray(dataset.features)
    context = dataset.context[np.asarray(dataset.indices)]
    sequences = features[context]
    labels = np.asarray(dataset.labels[np.asarray(dataset.indices)], dtype=np.int64)
    tensor_dataset = TensorDataset(
        torch.from_numpy(sequences.astype(np.float32, copy=False)),
        torch.from_numpy(labels),
    )
    return DataLoader(
        tensor_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        pin_memory=False, generator=generator, drop_last=False,
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Train a K=9 sleep sequence model")
    parser.add_argument("--cache-dir", default=str(_HERE.parent / "cache"))
    parser.add_argument("--out-dir", default=str(_HERE.parent / "results"))
    parser.add_argument("--data-root", default=None,
                        help="Sleep-EDF root for chain breaks / M? gap detection")
    parser.add_argument("--pretrained",
                        default=str(_HERE.parent / "backbone" / "best_mixed_model.pt"))
    parser.add_argument("--feature-dir", default=None,
                        help="feature cache directory (default derived from encoder hash and K)")
    parser.add_argument("--recompute-features", action="store_true")
    parser.add_argument("--context", type=int, default=9,
                        help="number of consecutive 30 s windows (odd, default 9)")
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--feature-workers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--no-class-weight", action="store_true", default=True)
    parser.add_argument("--class-weight", dest="no_class_weight",
                        action="store_false",
                        help="enable inverse-frequency class weighting")
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--select-metric", default="accuracy",
                        choices=["macro_f1", "accuracy", "kappa"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.context < 1 or args.context % 2 == 0:
        parser.error("--context must be a positive odd integer")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be >= 1")
    if not Path(args.pretrained).is_file():
        parser.error(f"pretrained encoder not found: {args.pretrained}")

    set_seed(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    use_amp = device.type == "cuda" and not args.no_amp
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_stats(cache_dir)
    stats = meta["normalization"]
    encoder_path = str(Path(args.pretrained).resolve())
    encoder_sha = _sha256(encoder_path)
    print(f"device: {device}  amp: {use_amp}  seed: {args.seed}")
    print(f"encoder: {encoder_path}")
    print(f"context K: {args.context}")

    feature_dir, feature_meta = build_or_load_features(
        args, device, stats, encoder_path, encoder_sha,
    )
    feature_dim = int(feature_meta["feature_dim"])
    context = int(feature_meta["context"])

    train_dataset = load_sequence_feature_dataset(
        feature_dir, cache_dir, "train",
    )
    val_dataset = load_sequence_feature_dataset(feature_dir, cache_dir, "val")
    test_dataset = load_sequence_feature_dataset(feature_dir, cache_dir, "test")

    generator = torch.Generator().manual_seed(args.seed)
    print("materializing K-window tensors ...", flush=True)
    train_loader = materialized_loader(
        train_dataset, args.batch_size, True, device, generator=generator,
    )
    val_loader = materialized_loader(
        val_dataset, args.batch_size, False, device,
    )
    test_loader = materialized_loader(
        test_dataset, args.batch_size, False, device,
    )
    print("train/val/test windows: %d / %d / %d"
          % (len(train_dataset), len(val_dataset), len(test_dataset)))
    print(f"sequence input: [B, {context}, {feature_dim}]")

    # PyTorch 2.11 on this Windows host can abort during interpreter teardown
    # after a cuDNN GRU backward pass. Disabling cuDNN for the sequence head
    # avoids that native crash; the small head is still fast on GPU.
    if device.type == "cuda":
        torch.backends.cudnn.enabled = False

    model_label = f"K={context} BiGRU (mixed encoder)"
    model_kwargs = {
        "context": context, "input_dim": feature_dim, "hidden": args.hidden,
        "layers": args.layers, "dropout": args.dropout,
        "num_classes": len(CLASS_NAMES),
    }
    model = build_sequence_classifier(**model_kwargs).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model={model_label}  trainable params: {trainable}")

    weights = None
    if not args.no_class_weight:
        weights = class_weights_from_labels(
            train_dataset.labels[np.asarray(train_dataset.indices)],
            power=args.class_weight_power, device=device,
        )
        print("class weights: " + ", ".join(
            f"{name}={value:.3f}" for name, value in zip(CLASS_NAMES, weights.tolist())
        ))
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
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
            use_amp, args.grad_clip,
        )
        scheduler.step()
        y_val, pred_val, _ = collect_predictions(
            model, val_loader, device, fetch_probabilities=False,
        )
        val_metrics = summarize_predictions(y_val, pred_val)
        elapsed = time.time() - started
        history.append(_history_row(epoch, train_loss, val_metrics, elapsed))
        print(
            f"epoch {epoch:03d}/{args.epochs:03d}  loss={train_loss:.4f}  "
            f"val_acc={val_metrics['accuracy']:.4f}  "
            f"val_macroF1={val_metrics['macro_f1']:.4f}  "
            f"val_kappa={val_metrics['kappa']:.4f}  ({elapsed:.1f}s)",
            flush=True,
        )
        score = val_metrics[args.select_metric]
        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "state_dict": model.state_dict(),
                "model_kwargs": model_kwargs,
                "model_label": model_label,
                "feature_dir": str(feature_dir.resolve()),
                "feature_meta": feature_meta,
                "encoder_sha256": encoder_sha,
                "encoder_metadata": load_encoder_metadata(encoder_path),
                "context": context,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "train_args": vars(args),
            }
            tmp_path = best_path.with_suffix(".tmp")
            torch.save(checkpoint, tmp_path)
            tmp_path.replace(best_path)
            print(f"  saved best_model.pt ({args.select_metric}={best_score:.4f})",
                  flush=True)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"early stopping: no improvement for {args.patience} epochs")
                break

    _write_history(out_dir / "history.csv", history)
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["state_dict"], strict=True)
    y_test, pred_test, prob_test = collect_predictions(
        model, test_loader, device, fetch_probabilities=True,
    )
    test_payload, test_json, test_csv, test_fig = save_evaluation_outputs(
        out_dir, test_dataset, y_test, pred_test, prob_test,
        prefix="test", title=f"Sleep staging ({model_label})",
    )

    report = {
        "args": vars(args),
        "encoder_path": encoder_path,
        "encoder_sha256": encoder_sha,
        "encoder_metadata": load_encoder_metadata(encoder_path),
        "feature_dir": str(feature_dir.resolve()),
        "feature_meta": feature_meta,
        "model_label": model_label,
        "model_kwargs": model_kwargs,
        "best_epoch": best_epoch,
        "best_val": best["val_metrics"],
        "test": test_payload,
        "history": history,
        "artifacts": {
            "checkpoint": str(best_path),
            "test_metrics": str(test_json),
            "test_predictions": str(test_csv),
            "test_confusion": str(test_fig) if test_fig else None,
        },
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print("\n=== HELD-OUT TEST (best validation checkpoint) ===")
    print("best epoch: %d  best val %s: %.4f"
          % (best_epoch, args.select_metric, best_score))
    print("accuracy=%.4f  macroF1=%.4f  kappa=%.4f"
          % (test_payload["accuracy"], test_payload["macro_f1"],
             test_payload["kappa"]))
    print("confusion (rows=true, cols=pred) W,N1,N2,N3,REM:")
    for row in test_payload["confusion"]:
        print("  " + " ".join(f"{value:5d}" for value in row))
    print("\nartifacts:")
    print(f"  checkpoint -> {best_path}")
    print(f"  report     -> {out_dir / 'report.json'}")
    print(f"  history    -> {out_dir / 'history.csv'}")
    print(f"  test json  -> {test_json}")


if __name__ == "__main__":
    main()
