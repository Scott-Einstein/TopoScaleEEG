"""Evaluate a trained K=9 sleep-staging sequence checkpoint.

The primary metric follows the Sleep-EDF protocol: macro F1 over the classes
that actually occur in the evaluated split, plus Cohen's kappa and per-class
recall. Macro F1 over all five fixed labels is also reported so runs with
different class coverage remain comparable.

Example::

    python sleep_evaluate.py --cache-dir cache \\
        --ckpt results/best_model.pt --split test

With HMM/Viterbi post-processing (tunes lambda on validation, reports test)::

    python sleep_evaluate.py --cache-dir cache \\
        --ckpt results/best_model.pt --hmm

By default the HMM uses the ``raw_only`` N1 policy required by this project:
N1 is kept exactly as predicted by the sequence model, while every other
stage is smoothed with the Viterbi path. Pass ``--hmm-n1-policy normal`` for
standard smoothing or ``preserve`` for the union policy used in v2.

Outputs (next to the checkpoint by default):
  eval_test.json, eval_test_predictions.csv, eval_test_confusion.png
  hmm/hmm_results.json, hmm/hmm_validation_sweep.csv,
  hmm/hmm_test_predictions.csv, hmm/hmm_transition.png,
  hmm/hmm_test_confusion.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from sleep_dataset import (  # noqa: E402
    CLASS_NAMES, LABEL_MAP, build_chain_breaks, crop_window, find_records,
    load_sequence_feature_dataset, load_stats, load_manifest, resolve_data_root,
)
from sleep_model import build_sequence_classifier  # noqa: E402


def make_eval_loader(feature_dir, cache_dir, split, batch_size=64, workers=0,
                     subjects=None):
    dataset = load_sequence_feature_dataset(
        feature_dir, cache_dir, split, subjects=subjects,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader


def collect_predictions(model, loader, device, fetch_probabilities=True):
    """Run inference and return (y_true, y_pred, probabilities-or-None)."""
    device = torch.device(device)
    model.to(device)
    model.eval()
    golds, preds, probs = [], [], []
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            probability = torch.softmax(logits.float(), dim=1)
            preds.append(probability.argmax(dim=1).cpu().numpy())
            golds.append(yb.numpy())
            if fetch_probabilities:
                probs.append(probability.cpu().numpy())
    y_true = np.concatenate(golds).astype(np.int64)
    y_pred = np.concatenate(preds).astype(np.int64)
    prob = np.concatenate(probs, axis=0) if fetch_probabilities else None
    return y_true, y_pred, prob


def summarize_predictions(y_true, y_pred, probs=None):
    """Compute accuracy, macro F1, kappa, confusion, per-class metrics."""
    from sklearn.metrics import (
        accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
        precision_recall_fscore_support,
    )

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(len(CLASS_NAMES)))
    if y_true.size == 0:
        raise ValueError("cannot summarize an empty prediction set")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    support = cm.sum(axis=1)
    present = [i for i in labels if support[i] > 0]
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0,
    )
    present_kappa = cohen_kappa_score(y_true, y_pred, labels=present)
    kappa = float(present_kappa) if np.isfinite(present_kappa) else 0.0

    pairs = []
    for i in labels:
        row_total = int(cm[i].sum())
        for j in labels:
            if i == j or cm[i, j] <= 0:
                continue
            pairs.append({
                "true": CLASS_NAMES[i],
                "pred": CLASS_NAMES[j],
                "count": int(cm[i, j]),
                "percent_of_true": float(100.0 * cm[i, j] / max(row_total, 1)),
            })
    pairs.sort(key=lambda item: (-item["count"], item["true"], item["pred"]))

    metrics = {
        "n": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present,
                                   average="macro", zero_division=0)),
        "macro_f1_all_classes": float(f1_score(y_true, y_pred, labels=labels,
                                               average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=present,
                                      average="weighted", zero_division=0)),
        "kappa": kappa,
        "classes_present": [CLASS_NAMES[i] for i in present],
        "missing_classes": [CLASS_NAMES[i] for i in labels if i not in present],
        "confusion": cm.tolist(),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i in labels
        },
        "most_confused": pairs[:8],
    }
    return metrics


def _plot_confusion(cm, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional visual artifact
        print(f"WARNING: matplotlib unavailable, no confusion figure: {exc}")
        return None

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted stage")
    ax.set_ylabel("True stage")
    ax.set_title("\n".join(textwrap.wrap(title, 55)), fontsize=10)
    row_sums = cm.sum(axis=1, keepdims=True)
    percentages = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float),
                            where=row_sums != 0)
    threshold = cm.max() * 0.6 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(j, i, f"{cm[i, j]}\n{100 * percentages[i, j]:.1f}%",
                    ha="center", va="center", color=color, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_evaluation_outputs(out_dir, dataset, y_true, y_pred, probs,
                            prefix="eval_test", title="Sleep staging"):
    """Write metrics JSON, per-epoch CSV, and a confusion matrix figure."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = summarize_predictions(y_true, y_pred, probs)
    payload = {"split": dataset.split, **metrics}

    json_path = out_dir / f"{prefix}.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    rows = dataset.metadata()
    if len(rows) != len(y_true):
        raise ValueError("metadata length does not match prediction length")
    csv_path = out_dir / f"{prefix}_predictions.csv"
    fields = ["record", "subject", "epoch", "y_true", "y_pred"]
    fields += [f"prob_{name}" for name in CLASS_NAMES]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            record = {
                "record": row["record"],
                "subject": row["subject"],
                "epoch": row["epoch"],
                "y_true": CLASS_NAMES[int(y_true[i])],
                "y_pred": CLASS_NAMES[int(y_pred[i])],
            }
            if probs is not None:
                record.update({
                    f"prob_{name}": f"{float(probs[i, k]):.6f}"
                    for k, name in enumerate(CLASS_NAMES)
                })
            writer.writerow(record)

    figure_path = _plot_confusion(
        metrics["confusion"], out_dir / f"{prefix}_confusion.png",
        f"{title} ({dataset.split}, n={len(y_true)})",
    )
    return payload, json_path, csv_path, figure_path


def _print_metrics(payload):
    print(
        f"split={payload['split']}  n={payload['n']}  "
        f"accuracy={payload['accuracy']:.4f}  macroF1={payload['macro_f1']:.4f}  "
        f"kappa={payload['kappa']:.4f}"
    )
    print("  macroF1(all 5 fixed labels)=%.4f  missing=%s"
          % (payload["macro_f1_all_classes"],
             ",".join(payload["missing_classes"]) or "none"))
    print("\nper-class:")
    print("  class   support   precision  recall     f1")
    for name in CLASS_NAMES:
        item = payload["per_class"][name]
        print(f"  {name:<5s} {item['support']:8d}   {item['precision']:.3f}   "
              f"{item['recall']:.3f}  {item['f1']:.3f}")
    print("\nconfusion matrix (rows=true, cols=pred), order W,N1,N2,N3,REM:")
    for row in payload["confusion"]:
        print("  " + " ".join(f"{value:5d}" for value in row))
    if payload["most_confused"]:
        print("\nmost-confused pairs:")
        for item in payload["most_confused"][:5]:
            print(f"  {item['true']:<3s} -> {item['pred']:<3s}: "
                  f"{item['count']:4d} ({item['percent_of_true']:.1f}% of true "
                  f"{item['true']})")


# ---------------------------------------------------------------------------
# Optional HMM / Viterbi post-processing
# ---------------------------------------------------------------------------
# Keep lambda > 0: the project requires HMM smoothing for every non-N1 stage.
DEFAULT_HMM_LAMBDAS = (
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0,
)


def _group_predictions_by_record(dataset, y_true, y_pred, probs):
    """Group flat predictions into per-night arrays for temporal smoothing."""
    metadata = dataset.metadata()
    if len(metadata) != len(y_true):
        raise ValueError("metadata length does not match prediction length")
    if probs is None:
        raise ValueError("HMM smoothing requires per-window probabilities")
    groups = {}
    for i, row in enumerate(metadata):
        record = row["record"]
        item = groups.setdefault(record, {
            "subject": row["subject"], "y_true": [], "y_pred": [], "prob": [],
        })
        item["y_true"].append(int(y_true[i]))
        item["y_pred"].append(int(y_pred[i]))
        item["prob"].append(np.asarray(probs[i], dtype=np.float64))
    for record, item in groups.items():
        item["y_true"] = np.asarray(item["y_true"], dtype=np.int64)
        item["y_pred"] = np.asarray(item["y_pred"], dtype=np.int64)
        item["prob"] = np.stack(item["prob"], axis=0)
    return groups


def _build_chain_breaks(cache_dir, data_root):
    """Mark windows that start a new temporally contiguous chain.

    ``M/?`` windows were dropped during preprocessing, so two consecutive
    cache rows are not necessarily 30 s apart. Hypnogram annotations recreate
    the original 30 s slots; a jump in that slot sequence is a chain break.
    """
    import mne

    entries = load_manifest(cache_dir)
    records_by_key = {record["key"]: record for record in find_records(data_root)}
    breaks = {}
    n_gaps = 0
    for entry in entries:
        record = records_by_key.get(entry["record"])
        if record is None:
            raise FileNotFoundError(
                f"cannot find EDF pair for {entry['record']} under {data_root}"
            )
        annotations = mne.read_annotations(record["hypnogram"])
        t0, t1 = crop_window(
            annotations.onset, annotations.duration, annotations.description,
        )
        slot_labels = []
        for onset, duration, description in zip(
            annotations.onset, annotations.duration, annotations.description,
        ):
            lo = max(float(onset), t0)
            hi = min(float(onset + duration), t1)
            if hi <= lo:
                continue
            n_slots = int(np.floor((hi - lo + 1e-6) / 30.0))
            if n_slots <= 0:
                continue
            label = LABEL_MAP.get(description, -1)
            slot_labels.extend([label] * n_slots)

        slot_labels = np.asarray(slot_labels, dtype=np.int64)
        labelled_slots = np.flatnonzero(slot_labels >= 0)
        reconstructed = slot_labels[labelled_slots]
        cached = np.load(
            Path(cache_dir) / "records" / f"{entry['record']}.labels.npy",
            allow_pickle=False,
        )
        n = len(cached)
        if len(reconstructed) < n or not np.array_equal(reconstructed[:n], cached):
            raise ValueError(
                f"{entry['record']}: cache labels do not match the hypnogram "
                "reconstructed from the current dataset; rebuild the cache"
            )
        local_breaks = np.flatnonzero(np.diff(labelled_slots[:n]) != 1) + 1
        starts_new = np.zeros(n, dtype=bool)
        starts_new[0] = True
        starts_new[local_breaks] = True
        breaks[entry["record"]] = starts_new
        n_gaps += int(len(local_breaks))
    return breaks, n_gaps


def _estimate_transitions(cache_dir, breaks, alpha=1.0):
    """Estimate P(y_t | y_{t-1}) from adjacent training windows only."""
    entries = load_manifest(cache_dir)
    counts = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.float64)
    for entry in entries:
        if entry["split"] != "train":
            continue
        labels = np.load(
            Path(cache_dir) / "records" / f"{entry['record']}.labels.npy",
            allow_pickle=False,
        ).astype(np.int64)
        starts_new = breaks[entry["record"]]
        if len(starts_new) != len(labels):
            raise ValueError(f"{entry['record']}: chain length does not match labels")
        valid = ~starts_new[1:]
        np.add.at(counts, (labels[:-1][valid], labels[1:][valid]), 1.0)
    if counts.sum() == 0:
        raise RuntimeError("no adjacent training transitions found")
    probabilities = counts + float(alpha)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return counts, probabilities


def _viterbi(log_emission, log_transition):
    """Viterbi decoding for one contiguous chain."""
    n_steps, n_classes = log_emission.shape
    if n_steps == 0:
        return np.empty(0, dtype=np.int64)
    dp = log_emission[0].copy()
    back = np.zeros((n_steps, n_classes), dtype=np.int16)
    for t in range(1, n_steps):
        scores = dp[:, None] + log_transition
        back[t] = np.argmax(scores, axis=0)
        dp = scores[back[t], np.arange(n_classes)] + log_emission[t]
    path = np.empty(n_steps, dtype=np.int64)
    path[-1] = int(np.argmax(dp))
    for t in range(n_steps - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _smooth_prediction_records(records, breaks, log_transition, lam):
    """Run Viterbi inside every contiguous chain of every record."""
    result = {}
    for record, data in records.items():
        starts_new = breaks.get(record)
        if starts_new is None:
            raise KeyError(f"{record}: no chain information")
        if len(starts_new) != len(data["y_true"]):
            raise ValueError(f"{record}: chain length does not match predictions")
        log_emission = np.log(np.clip(data["prob"], 1e-12, 1.0))
        smoothed = np.empty(len(starts_new), dtype=np.int64)
        starts = np.flatnonzero(starts_new)
        ends = np.r_[starts[1:], len(starts_new)]
        for start, end in zip(starts, ends):
            smoothed[start:end] = _viterbi(
                log_emission[start:end], lam * log_transition,
            )
        result[record] = smoothed
    return result


def _apply_n1_policy(records, smoothed, policy):
    """Optionally override Viterbi's N1 decisions with the base model's N1.

    preserve : final is N1 if either base or Viterbi says N1; otherwise Viterbi.
    raw_only : N1 is decided only by the base model; HMM still smooths all
               non-N1 stages.
    """
    if policy == "normal":
        return smoothed
    if policy not in ("preserve", "raw_only"):
        raise ValueError(f"unknown N1 policy: {policy}")
    n1 = CLASS_NAMES.index("N1")
    result = {}
    for record, path in smoothed.items():
        raw = records[record]["y_pred"]
        if policy == "preserve":
            final = np.where((raw == n1) | (path == n1), n1, path)
        else:
            final = np.where((raw == n1) | (path == n1), raw, path)
        result[record] = final.astype(np.int64)
    return result


def _save_hmm_sweep(path, sweep):
    fields = ["lambda", "accuracy", "macro_f1", "macro_f1_all_classes", "kappa"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sweep:
            writer.writerow({key: row[key] for key in fields})


def _save_hmm_test_predictions(path, records, smoothed):
    fields = ["record", "subject", "epoch", "y_true", "y_pred", "y_pred_hmm"]
    fields += [f"prob_{name}" for name in CLASS_NAMES]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record, data in records.items():
            for epoch in range(len(data["y_true"])):
                row = {
                    "record": record,
                    "subject": data["subject"],
                    "epoch": epoch,
                    "y_true": CLASS_NAMES[int(data["y_true"][epoch])],
                    "y_pred": CLASS_NAMES[int(data["y_pred"][epoch])],
                    "y_pred_hmm": CLASS_NAMES[int(smoothed[record][epoch])],
                }
                row.update({
                    column: f"{data['prob'][epoch, i]:.6f}"
                    for i, column in enumerate(
                        [f"prob_{name}" for name in CLASS_NAMES]
                    )
                })
                writer.writerow(row)


def _plot_transition(probabilities, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"WARNING: cannot draw transition matrix: {exc}")
        return None
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(probabilities, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Next stage")
    ax.set_ylabel("Current stage")
    ax.set_title("Training stage transition probabilities")
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            color = "white" if probabilities[i, j] > 0.55 else "black"
            ax.text(j, i, f"{probabilities[i, j]:.3f}", ha="center",
                    va="center", color=color, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_hmm_postprocess(cache_dir, out_dir, val_dataset, y_val_true, y_val_pred,
                        val_probs, test_dataset, y_test_true, y_test_pred,
                        test_probs, *, data_root=None, select_metric="macro_f1",
                        transition_alpha=1.0, lambdas=None, model_label="base",
                        hmm_out_dir=None, n1_policy="normal"):
    """Tune Viterbi smoothing on validation and report test once.

    The transition matrix is estimated from training labels only. Missing
    ``M/?`` windows and night boundaries break the chain.
    """
    if lambdas is None:
        lambdas = [float(x) for x in DEFAULT_HMM_LAMBDAS]
    if n1_policy not in ("normal", "preserve", "raw_only"):
        raise ValueError(f"unknown N1 policy: {n1_policy}")
    data_root = resolve_data_root(data_root)
    val_records = _group_predictions_by_record(
        val_dataset, y_val_true, y_val_pred, val_probs,
    )
    test_records = _group_predictions_by_record(
        test_dataset, y_test_true, y_test_pred, test_probs,
    )

    print("\nbuilding contiguous chains from hypnograms ...", flush=True)
    breaks, n_gaps = _build_chain_breaks(cache_dir, data_root)
    counts, transitions = _estimate_transitions(
        cache_dir, breaks, alpha=transition_alpha,
    )
    log_transition = np.log(transitions)
    print(f"training transitions: {int(counts.sum())}  "
          f"chain gaps across all nights: {n_gaps}")

    baseline_val = summarize_predictions(y_val_true, y_val_pred)
    print(f"validation baseline: acc={baseline_val['accuracy']:.4f} "
          f"macroF1={baseline_val['macro_f1']:.4f} "
          f"kappa={baseline_val['kappa']:.4f}")

    y_val_true = np.asarray(y_val_true, dtype=np.int64)
    sweep = []
    for lam in lambdas:
        if lam == 0:
            smoothed = {
                record: data["y_pred"] for record, data in val_records.items()
            }
        else:
            smoothed = _smooth_prediction_records(
                val_records, breaks, log_transition, lam,
            )
        smoothed = _apply_n1_policy(val_records, smoothed, n1_policy)
        y_val_hmm = np.concatenate([smoothed[record] for record in val_records])
        result = summarize_predictions(y_val_true, y_val_hmm)
        result["lambda"] = float(lam)
        sweep.append(result)
        print(f"  lambda={lam:4.2f}  val acc={result['accuracy']:.4f}  "
              f"macroF1={result['macro_f1']:.4f}  kappa={result['kappa']:.4f}")

    best = max(sweep, key=lambda row: (
        row[select_metric], row["accuracy"], row["macro_f1"],
    ))
    best_lambda = float(best["lambda"])
    print(f"selected lambda={best_lambda:g} by validation {select_metric}")

    baseline_test = summarize_predictions(y_test_true, y_test_pred)
    smoothed_test = _smooth_prediction_records(
        test_records, breaks, log_transition, best_lambda,
    )
    smoothed_test = _apply_n1_policy(test_records, smoothed_test, n1_policy)
    y_test_hmm = np.concatenate(
        [smoothed_test[record] for record in test_records]
    )
    hmm_test = summarize_predictions(y_test_true, y_test_hmm)

    out_dir = Path(out_dir)
    hmm_dir = Path(hmm_out_dir) if hmm_out_dir else out_dir / "hmm"
    hmm_dir.mkdir(parents=True, exist_ok=True)
    _save_hmm_sweep(hmm_dir / "hmm_validation_sweep.csv", sweep)
    _save_hmm_test_predictions(
        hmm_dir / "hmm_test_predictions.csv", test_records, smoothed_test,
    )
    transition_path = _plot_transition(
        transitions, hmm_dir / "hmm_transition.png",
    )
    confusion_path = _plot_confusion(
        hmm_test["confusion"], hmm_dir / "hmm_test_confusion.png",
        f"Sleep staging ({model_label} + HMM"
        + (f", N1={n1_policy}" if n1_policy != "normal" else "")
        + f", λ={best_lambda:g}) "
        f"(test, n={len(y_test_true)})",
    )

    def improvement(before, after):
        return {
            key: float(after[key] - before[key])
            for key in ("accuracy", "macro_f1", "kappa")
        }

    payload = {
        "method": "HMM/Viterbi post-processing, train-only transition matrix",
        "select_metric": select_metric,
        "n1_policy": n1_policy,
        "selected_lambda": best_lambda,
        "transition_alpha": transition_alpha,
        "n_training_transitions": int(counts.sum()),
        "n_chain_gaps": int(n_gaps),
        "transition_counts": counts.tolist(),
        "transition_probabilities": transitions.tolist(),
        "validation": sweep,
        "baseline_validation": baseline_val,
        "best_validation": best,
        "baseline_test": baseline_test,
        "hmm_test": hmm_test,
        "test_improvement": improvement(baseline_test, hmm_test),
        "files": {
            "validation_sweep": str(hmm_dir / "hmm_validation_sweep.csv"),
            "test_predictions": str(hmm_dir / "hmm_test_predictions.csv"),
            "transition_plot": str(transition_path) if transition_path else None,
            "test_confusion_plot": str(confusion_path) if confusion_path else None,
        },
    }
    with open(hmm_dir / "hmm_results.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    print("\n=== HMM TEST (lambda selected on validation) ===")
    print(f"lambda={best_lambda:g}")
    print("before: acc=%.4f macroF1=%.4f kappa=%.4f"
          % (baseline_test["accuracy"], baseline_test["macro_f1"],
             baseline_test["kappa"]))
    print("after : acc=%.4f macroF1=%.4f kappa=%.4f"
          % (hmm_test["accuracy"], hmm_test["macro_f1"], hmm_test["kappa"]))
    print("delta : acc=%+.4f macroF1=%+.4f kappa=%+.4f"
          % (payload["test_improvement"]["accuracy"],
             payload["test_improvement"]["macro_f1"],
             payload["test_improvement"]["kappa"]))
    print("artifacts:")
    for name, path in payload["files"].items():
        if path:
            print(f"  {name}: {path}")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Evaluate a K=9 sleep-staging checkpoint")
    parser.add_argument("--cache-dir", default=str(_HERE.parent / "cache"))
    parser.add_argument("--ckpt", default=str(_HERE.parent / "results" / "best_model.pt"))
    parser.add_argument("--feature-dir", default=None,
                        help="feature cache directory (default: path stored in checkpoint)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--subjects", default=None,
                        help="comma-separated subject ids to include, e.g. 4,64")
    parser.add_argument("--data-root", default=None,
                        help="Sleep-EDF root (only needed for --hmm gap detection)")
    parser.add_argument("--hmm", action="store_true",
                        help="run HMM/Viterbi smoothing: tune lambda on validation, "
                             "then report the test split (implies --split test)")
    parser.add_argument("--hmm-select-metric", default="macro_f1",
                        choices=["macro_f1", "accuracy", "kappa"],
                        help="validation metric used to select the HMM lambda")
    parser.add_argument("--hmm-alpha", type=float, default=1.0,
                        help="Laplace pseudo-count for transition probabilities")
    parser.add_argument("--hmm-lambdas", default=None,
                        help="comma-separated smoothing strengths; default is a fixed grid")
    parser.add_argument("--hmm-out-dir", default=None,
                        help="HMM output directory (default: <out-dir>/hmm)")
    parser.add_argument("--hmm-n1-policy", default="raw_only",
                        choices=["normal", "preserve", "raw_only"],
                        help="how to handle N1 during HMM post-processing: "
                             "normal, preserve base/Viterbi N1 union, or "
                             "raw_only (N1 decided only by the base model)")
    args = parser.parse_args()

    if args.hmm and args.split != "test":
        parser.error("--hmm always tunes on val and reports test; use --split test")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model_label = ckpt.get("model_label", "K=9 BiGRU")
    kwargs = ckpt.get("model_kwargs") or {
        "context": 9, "input_dim": 128, "hidden": 128, "layers": 2,
        "dropout": 0.3, "num_classes": len(CLASS_NAMES),
    }
    model = build_sequence_classifier(**kwargs)
    model.load_state_dict(ckpt["state_dict"], strict=True)

    feature_dir = Path(args.feature_dir or ckpt.get("feature_dir", ""))
    if not str(feature_dir) or not feature_dir.is_dir():
        parser.error(
            "feature cache directory not found. Pass --feature-dir or train "
            "the sequence model with sleep_train.py first."
        )
    feature_meta_path = feature_dir / "feature_meta.json"
    if feature_meta_path.is_file():
        with open(feature_meta_path, encoding="utf-8") as handle:
            feature_meta = json.load(handle)
        if int(feature_meta.get("context", kwargs["context"])) != int(kwargs["context"]):
            parser.error("feature cache context does not match the checkpoint context")

    subjects = None
    if args.subjects:
        subjects = [int(part) for part in args.subjects.split(",") if part.strip()]

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.ckpt).parent
    prefix = args.prefix or f"eval_{args.split}"

    if args.hmm:
        # Validation predictions are only used to choose lambda. The test
        # inference below is the final test evaluation for this run.
        val_dataset, val_loader = make_eval_loader(
            feature_dir, args.cache_dir, "val", args.batch_size, args.workers,
        )
        y_val_true, y_val_pred, val_probs = collect_predictions(
            model, val_loader, device, fetch_probabilities=True,
        )
        test_dataset, test_loader = make_eval_loader(
            feature_dir, args.cache_dir, "test", args.batch_size, args.workers,
            subjects=subjects,
        )
        y_test_true, y_test_pred, test_probs = collect_predictions(
            model, test_loader, device, fetch_probabilities=True,
        )
        save_evaluation_outputs(
            out_dir, test_dataset, y_test_true, y_test_pred, test_probs,
            prefix=prefix, title=f"Sleep staging ({model_label})",
        )
        lambdas = None
        if args.hmm_lambdas:
            lambdas = [float(part) for part in args.hmm_lambdas.split(",")
                       if part.strip()]
        run_hmm_postprocess(
            args.cache_dir, out_dir, val_dataset, y_val_true, y_val_pred,
            val_probs, test_dataset, y_test_true, y_test_pred, test_probs,
            data_root=args.data_root, select_metric=args.hmm_select_metric,
            transition_alpha=args.hmm_alpha, lambdas=lambdas,
            model_label=model_label, hmm_out_dir=args.hmm_out_dir,
            n1_policy=args.hmm_n1_policy,
        )
        print(f"\nbaseline test metrics -> {out_dir / (prefix + '.json')}")
        print(f"baseline test figure  -> {out_dir / (prefix + '_confusion.png')}")
        return

    dataset, loader = make_eval_loader(
        feature_dir, args.cache_dir, args.split, args.batch_size, args.workers,
        subjects=subjects,
    )
    y_true, y_pred, probs = collect_predictions(model, loader, device)
    payload, json_path, csv_path, figure_path = save_evaluation_outputs(
        out_dir, dataset, y_true, y_pred, probs, prefix=prefix,
        title=f"Sleep staging ({model_label})",
    )
    _print_metrics(payload)
    print(f"\nmetrics  -> {json_path}")
    print(f"epochs   -> {csv_path}")
    if figure_path:
        print(f"figure   -> {figure_path}")


if __name__ == "__main__":
    main()
