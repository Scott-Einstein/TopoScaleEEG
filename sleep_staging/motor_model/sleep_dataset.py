"""Sleep-EDF Expanded labels, preprocessing, subject split, and cache.

Protocol (kept consistent with ``Sleep-EDF/README.md`` in TopoScaleEEG):
  * Sleep Cassette (SC) only: 153 records, 78 subjects.
  * Pair PSG/Hypnogram by the first 7 characters of the filename.
  * Two bipolar EEG leads, ``EEG Fpz-Cz`` and ``EEG Pz-Oz``; no re-reference.
  * Keep at most 30 min of wakefulness at each end of the night.
  * 30 s epochs aligned to the hypnogram; band-pass 0.3-35 Hz (low frequency
    is essential for N3), then robust global normalization.
  * R&K -> 5 classes: W=0, N1=1, N2=2, N3=3 (stage 3 + stage 4), REM=4;
    ``Movement time`` and ``Sleep stage ?`` are discarded.
  * Subject-level 70/15/15 split with seed 2026; both nights of a subject stay
    in the same split.
  * Normalization median/IQR is estimated from training-subject windows only.

Output layout::

    cache/
      manifest.csv                  one row per night
      splits.csv                    one row per subject
      stats.json                    normalization + split metadata
      records/<record>.npy          (n_epochs, 2, 3000) float32, microvolts
      records/<record>.labels.npy   (n_epochs,) int64, 0-4

The windows are *not* copied into one giant array: each night stays a memory-
mappable file so training a full dataset does not require dozens of GB of RAM.

Quick check with the first ten nights (small train/val/test subsets)::

    python sleep_dataset.py --limit-records 10 --cache-dir cache_smoke

Full preprocessing::

    python sleep_dataset.py --cache-dir cache

The data root is resolved automatically (the task path, then the locally
discovered Sleep-EDF folder); pass --data-root to override it.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Label and data contract
# ---------------------------------------------------------------------------
CLASS_NAMES = ("W", "N1", "N2", "N3", "REM")
LABEL_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,   # R&K stages 3 and 4 merge into AASM N3
    "Sleep stage R": 4,
}
EVENT_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
SLEEP_DESCRIPTIONS = (
    "Sleep stage 1", "Sleep stage 2", "Sleep stage 3", "Sleep stage 4",
    "Sleep stage R",
)
EEG_PICKS = ("EEG Fpz-Cz", "EEG Pz-Oz")
TARGET_FS = 100.0
EPOCH_SEC = 30.0
CROP_WAKE_SEC = 30 * 60
DEFAULT_BAND = (0.3, 35.0)

SPLIT_SEED = 2026
SPLIT_RATIOS = (0.70, 0.15, 0.15)

# The path named in the task; a locally discovered fallback keeps the script
# runnable when the data was downloaded elsewhere.
DEFAULT_DATA_ROOT = r"D:\课程\硕士\sleep"
FALLBACK_DATA_ROOTS = (
    r"D:\pyLabs\sleep\sleep-edf-database-expanded-1.0.0",
)

_PSG_RE = re.compile(r"^(SC4|ST7)(\d{2})(\d)([A-Z])0-PSG\.edf$", re.IGNORECASE)
_HYP_RE = re.compile(r"^(SC4|ST7)(\d{2})(\d)([A-Z])[A-Z]-Hypnogram\.edf$", re.IGNORECASE)
_PREFIX = {"SC4": "SC", "ST7": "ST"}

MANIFEST_FIELDS = (
    "record", "subject", "night", "batch", "split", "file", "n_windows",
    "n_W", "n_N1", "n_N2", "n_N3", "n_REM",
)


def resolve_data_root(value=None):
    """Resolve --data-root, falling back to the dataset found on this machine."""
    if value:
        root = Path(value)
        if not root.is_dir():
            raise FileNotFoundError(f"Sleep-EDF data root not found: {root}")
        return root

    env = os.environ.get("SLEEP_EDF_ROOT")
    candidates = [Path(env)] if env else [Path(DEFAULT_DATA_ROOT)]
    if not env:
        candidates += [Path(p) for p in FALLBACK_DATA_ROOTS]
        candidates += [Path.cwd() / "data" / "sleep-edf"]
    for root in candidates:
        if root.is_dir():
            return root
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Sleep-EDF data root not found. Tried: {tried}. "
        "Pass --data-root with the folder containing sleep-cassette/ and "
        "sleep-telemetry/."
    )


# ---------------------------------------------------------------------------
# Discovery and reading
# ---------------------------------------------------------------------------
def find_records(data_root, study="SC"):
    """Pair every PSG with its Hypnogram by the first seven filename chars."""
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"data root not found: {root}")

    pairs = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() != ".edf" or not path.is_file():
            continue
        psg = _PSG_RE.match(path.name)
        hyp = _HYP_RE.match(path.name) if psg is None else None
        match = psg or hyp
        if match is None:
            continue

        code = _PREFIX[match.group(1).upper()]
        if study and code != study.upper():
            continue
        prefix = (
            f"{match.group(1).upper()}{match.group(2)}"
            f"{match.group(3)}{match.group(4).upper()}"
        )
        entry = pairs.setdefault(prefix, {
            "study": code,
            "subject": int(match.group(2)),
            "night": int(match.group(3)),
            "batch": match.group(4).upper(),
            "psg": None,
            "hypnogram": None,
        })
        entry["psg" if psg is not None else "hypnogram"] = path

    records = []
    for prefix, entry in pairs.items():
        if entry["psg"] is None or entry["hypnogram"] is None:
            continue
        entry["key"] = f"{entry['study']}{entry['subject']:02d}-{entry['night']}{entry['batch']}"
        entry["prefix"] = prefix
        records.append(entry)
    records.sort(key=lambda r: (r["study"], r["subject"], r["night"], r["batch"]))
    return records


def crop_window(onset, duration, description, wake_sec=CROP_WAKE_SEC):
    """Return (t0, t1) keeping at most wake_sec of wake at either end."""
    mask = np.array([desc in SLEEP_DESCRIPTIONS for desc in description], dtype=bool)
    if not mask.any():
        end = float((onset + duration).max()) if len(onset) else 0.0
        return 0.0, end
    t0 = max(0.0, float(onset[mask].min()) - wake_sec)
    t1 = float((onset + duration)[mask].max()) + wake_sec
    return t0, t1


def _rename_to_canonical(raw, picks=EEG_PICKS):
    """Tolerate EDF channel-name variants such as trailing dots."""
    rename = {}
    for want in picks:
        if want in raw.ch_names:
            continue
        want_tail = want.lower().split(" ", 1)[-1]
        for have in raw.ch_names:
            have_tail = have.strip(".").lower().split(" ", 1)[-1]
            if have_tail == want_tail:
                rename[have] = want
                break
    if rename:
        raw.rename_channels(rename)


def load_epoch_record(record, crop_wake=True, band=None):
    """Read one PSG/Hypnogram pair and return (X, y, info).

    X : float32 (n_epochs, 2, 3000), physical microvolts
    y : int64 (n_epochs,), values 0-4
    """
    import mne

    if record["psg"] is None or record["hypnogram"] is None:
        raise FileNotFoundError(f"{record['key']} is missing PSG or Hypnogram")

    try:
        raw = mne.io.read_raw_edf(
            record["psg"], preload=False, stim_channel=None,
            include=list(EEG_PICKS), verbose="ERROR",
        )
    except ValueError:
        # Some EDFs spell a channel differently; read all and map by name.
        raw = mne.io.read_raw_edf(
            record["psg"], preload=False, stim_channel=None, verbose="ERROR",
        )
        _rename_to_canonical(raw)

    missing = [name for name in EEG_PICKS if name not in raw.ch_names]
    if missing:
        raise ValueError(
            f"{record['key']} missing leads {missing}; found {raw.ch_names}"
        )
    raw.pick(list(EEG_PICKS))
    if tuple(raw.ch_names) != EEG_PICKS:
        raw.reorder_channels(list(EEG_PICKS))

    # Crop only the annotations. Cropping raw itself would change first_time
    # while annotation onsets stay absolute (a documented MNE pitfall).
    annot = mne.read_annotations(record["hypnogram"])
    if crop_wake:
        t0, t1 = crop_window(annot.onset, annot.duration, annot.description)
    else:
        t0, t1 = 0.0, float((annot.onset + annot.duration).max())
    t1 = min(t1, float(raw.times[-1]))
    if not crop_wake:
        t0 = max(0.0, t0)
    if t1 <= t0:
        raise ValueError(f"{record['key']} has an empty analysis interval")
    annot.crop(tmin=t0, tmax=t1, emit_warning=False)
    raw.set_annotations(annot, emit_warning=False)

    raw.load_data(verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    if abs(sfreq - TARGET_FS) > 1e-6:
        raw.resample(TARGET_FS, verbose="ERROR")
        sfreq = float(raw.info["sfreq"])

    # Sleep needs the low frequencies (slow waves, K-complexes). Do not reuse
    # the 8-30 Hz motor-imagery filter.
    if band is not None:
        lo, hi = (float(band[0]), float(band[1]))
        hi = min(hi, sfreq / 2.0 - 1.0)
        if hi > 0 and hi > lo:
            raw.filter(
                l_freq=lo if lo > 0 else None, h_freq=hi,
                method="fir", phase="zero",
                fir_window="hamming", verbose="ERROR",
            )

    # 3 and 4 both map to N3, so events_from_annotations receives the duplicate
    # mapping; Epochs needs a unique one.
    events, _ = mne.events_from_annotations(
        raw, event_id=LABEL_MAP, chunk_duration=EPOCH_SEC, verbose="ERROR",
    )
    if len(events) == 0:
        raise ValueError(f"{record['key']} produced no labelled epochs")

    # 18 Sleep Cassette nights have no N3 at all (a real scoring property).
    # MNE raises if an event_id key has no matching events, so pass only the
    # classes present in this night; the numeric labels stay 0-4.
    present_event_id = {
        name: EVENT_ID[name] for name in CLASS_NAMES
        if np.any(events[:, 2] == EVENT_ID[name])
    }
    if not present_event_id:
        raise ValueError(f"{record['key']} produced no events in the 5-class map")

    epochs = mne.Epochs(
        raw, events, event_id=present_event_id, tmin=0.0,
        tmax=EPOCH_SEC - 1.0 / sfreq, baseline=None, preload=True,
        verbose="ERROR",
    )
    if len(epochs) == 0:
        raise ValueError(f"{record['key']} produced no usable epochs")

    X = (epochs.get_data(copy=True) * 1e6).astype(np.float32)  # V -> uV
    y = epochs.events[:, -1].astype(np.int64)
    finite = np.isfinite(X).all(axis=(1, 2))
    if not finite.all():
        X, y = X[finite], y[finite]
    if len(y) == 0:
        raise ValueError(f"{record['key']} has no finite epochs")

    info = {
        "sfreq": sfreq,
        "t0": float(t0),
        "t1": float(t1),
        "n_windows": int(len(y)),
        "counts": {name: int(c) for name, c in zip(CLASS_NAMES, np.bincount(y, minlength=5))},
    }
    return X, y, info


# ---------------------------------------------------------------------------
# Subject split and normalization
# ---------------------------------------------------------------------------
def split_subjects(subjects, seed=SPLIT_SEED, ratios=SPLIT_RATIOS):
    """Return {subject: split}; reproduces Sleep-EDF/scripts/make_splits.py."""
    uniq = sorted(set(subjects))
    n = len(uniq)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    if min(n_train, n_val, n - n_train - n_val) < 1:
        raise ValueError(f"not enough subjects ({n}) for a 70/15/15 split")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    mapping = {}
    for rank, index in enumerate(order):
        if rank < n_train:
            name = "train"
        elif rank < n_train + n_val:
            name = "val"
        else:
            name = "test"
        mapping[uniq[int(index)]] = name
    return mapping


def compute_normalization(entries, cache_dir, max_values_per_record=200_000):
    """Global median/IQR over training-subject windows only.

    Values are sampled deterministically from every training night, which
    keeps the estimate stable without materializing all training samples at
    once. The returned keys match the TopoScale pretraining convention.
    """
    parts = []
    for entry in entries:
        if entry["split"] != "train":
            continue
        path = Path(cache_dir) / entry["file"]
        arr = np.load(path, mmap_mode="r")
        flat = arr.reshape(-1)
        stride = max(1, flat.size // max_values_per_record)
        sample = np.asarray(flat[::stride], dtype=np.float64)
        sample = sample[np.isfinite(sample)]
        if sample.size:
            parts.append(sample)
    if not parts:
        raise RuntimeError(
            "No training-subject windows available for normalization; "
            "include at least one train night in the cache."
        )
    values = np.concatenate(parts)
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    iqr = float(q75 - q25)
    if not np.isfinite(median) or iqr < 1e-8:
        raise RuntimeError(f"invalid normalization statistics: median={median}, iqr={iqr}")
    return {
        "median_uV": float(median),
        "iqr_uV": iqr,
        "n_sampled_values": int(values.size),
        "source": "training subjects only",
        "method": "per-amplitude median/IQR, deterministic strided sample",
    }


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------
def _write_manifest(entries, cache_dir):
    path = Path(cache_dir) / "manifest.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for entry in entries:
            writer.writerow({key: entry[key] for key in MANIFEST_FIELDS})
    return path


def _write_splits(entries, cache_dir):
    by_subject = defaultdict(list)
    for entry in entries:
        by_subject[entry["subject"]].append(entry)
    path = Path(cache_dir) / "splits.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("subject", "split", "n_nights", "records", "n_windows"),
        )
        writer.writeheader()
        for subject in sorted(by_subject):
            items = by_subject[subject]
            writer.writerow({
                "subject": subject,
                "split": items[0]["split"],
                "n_nights": len(items),
                "records": "|".join(e["record"] for e in items),
                "n_windows": sum(e["n_windows"] for e in items),
            })
    return path


def load_manifest(cache_dir):
    """Read manifest.csv back with numeric fields converted."""
    path = Path(cache_dir) / "manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    entries = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            entry = dict(row)
            entry["subject"] = int(entry["subject"])
            entry["night"] = int(entry["night"])
            entry["n_windows"] = int(entry["n_windows"])
            for name in CLASS_NAMES:
                entry[f"n_{name}"] = int(entry[f"n_{name}"])
            entries.append(entry)
    return entries


def load_stats(cache_dir):
    path = Path(cache_dir) / "stats.json"
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def build_cache(data_root, cache_dir, study="SC", limit_records=None,
                resume=False, crop_wake=True, band=DEFAULT_BAND):
    """Read the EDFs, write per-night arrays, and compute training stats."""
    data_root = resolve_data_root(data_root)
    cache_dir = Path(cache_dir)
    records_dir = cache_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    records = find_records(data_root, study=study)
    if not records:
        raise RuntimeError(f"No paired PSG/Hypnogram records found under {data_root}")

    # Split over *all* discovered subjects before optional limiting, so a
    # smoke-test cache uses the same subject assignment as the full cache.
    subject_split = split_subjects({r["subject"] for r in records})
    if limit_records is not None:
        records = records[:max(1, int(limit_records))]

    entries = []
    started = time.time()
    for i, record in enumerate(records, 1):
        x_path = records_dir / f"{record['key']}.npy"
        y_path = records_dir / f"{record['key']}.labels.npy"
        t0 = time.time()
        if resume and x_path.is_file() and y_path.is_file():
            x = np.load(x_path, mmap_mode="r")
            y = np.load(y_path, mmap_mode="r")
            info = {
                "t0": float("nan"), "t1": float("nan"),
                "n_windows": int(len(y)),
                "counts": {name: int(c) for name, c in zip(
                    CLASS_NAMES, np.bincount(np.asarray(y), minlength=5))},
            }
            note = "resumed"
        else:
            x, y, info = load_epoch_record(record, crop_wake=crop_wake, band=band)
            np.save(x_path, x)
            np.save(y_path, y)
            note = "read"

        entry = {
            "record": record["key"],
            "subject": record["subject"],
            "night": record["night"],
            "batch": record["batch"],
            "split": subject_split[record["subject"]],
            "file": f"records/{record['key']}.npy",
            "n_windows": info["n_windows"],
        }
        for name in CLASS_NAMES:
            entry[f"n_{name}"] = info["counts"][name]
        entries.append(entry)
        print(
            f"[{i:3d}/{len(records)}] {record['key']:<9s} {entry['split']:<5s} "
            f"windows={entry['n_windows']:5d}  {note:<7s} {time.time() - t0:5.1f}s",
            flush=True,
        )

    _write_manifest(entries, cache_dir)
    _write_splits(entries, cache_dir)
    stats = compute_normalization(entries, cache_dir)

    counts = Counter()
    for entry in entries:
        counts.update({name: entry[f"n_{name}"] for name in CLASS_NAMES})
    split_summary = {}
    for split in ("train", "val", "test"):
        subset = [e for e in entries if e["split"] == split]
        split_summary[split] = {
            "subjects": len({e["subject"] for e in subset}),
            "nights": len(subset),
            "windows": sum(e["n_windows"] for e in subset),
        }
    payload = {
        "data_root": str(data_root),
        "study": study,
        "band_hz": list(band) if band is not None else None,
        "crop_wake_sec": CROP_WAKE_SEC if crop_wake else None,
        "epoch_sec": EPOCH_SEC,
        "class_names": list(CLASS_NAMES),
        "split_seed": SPLIT_SEED,
        "split_ratios": list(SPLIT_RATIOS),
        "normalization": stats,
        "class_counts": dict(counts),
        "splits": split_summary,
        "n_records": len(entries),
        "limited": limit_records is not None,
    }
    with open(cache_dir / "stats.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    with open(cache_dir / "splits.json", "w", encoding="utf-8") as handle:
        json.dump(
            {str(k): v for k, v in sorted(subject_split.items())},
            handle, indent=2,
        )

    print(f"\nCache -> {cache_dir}")
    print(f"normalization: median={stats['median_uV']:.3f} uV, "
          f"IQR={stats['iqr_uV']:.3f} uV")
    for split in ("train", "val", "test"):
        s = split_summary[split]
        print(f"  {split:<5s}: {s['subjects']:2d} subjects, {s['nights']:3d} nights, "
              f"{s['windows']:6d} windows")
    print(f"  classes: {dict(counts)}")
    print(f"  done in {time.time() - started:.1f}s")
    return payload


# ---------------------------------------------------------------------------
# Torch-compatible dataset (returns numpy arrays; default DataLoader collates)
# ---------------------------------------------------------------------------
class SleepEDFDataset:
    """Map-style dataset over the per-night arrays created by build_cache."""

    def __init__(self, cache_dir, split="train", stats=None, subjects=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"unknown split: {split}")
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.entries = [e for e in load_manifest(cache_dir) if e["split"] == split]
        if subjects is not None:
            wanted = {int(subject) for subject in subjects}
            self.entries = [e for e in self.entries if e["subject"] in wanted]
        if not self.entries:
            extra = f" for subjects {sorted(wanted)}" if subjects is not None else ""
            raise ValueError(f"no records in split {split!r}{extra} under {cache_dir}")
        self.stats = stats if stats is not None else load_stats(cache_dir)["normalization"]
        self.median = float(self.stats["median_uV"])
        self.iqr = float(self.stats["iqr_uV"])
        if not np.isfinite(self.median) or self.iqr <= 0:
            raise ValueError(f"bad normalization stats: {self.stats}")

        self._offset = np.cumsum([0] + [e["n_windows"] for e in self.entries])
        self._sizes = np.diff(self._offset)
        self._arrays = {}
        self._labels = {}

    def __len__(self):
        return int(self._offset[-1])

    def _get_array(self, record, labels=False):
        cache = self._labels if labels else self._arrays
        if record not in cache:
            filename = f"{record}.labels.npy" if labels else f"{record}.npy"
            path = self.cache_dir / "records" / filename
            if not path.is_file():
                raise FileNotFoundError(f"cache file missing: {path}")
            cache[record] = np.load(path, mmap_mode="r")
        return cache[record]

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        rec_idx = int(np.searchsorted(self._offset, index, side="right") - 1)
        local = int(index - self._offset[rec_idx])
        entry = self.entries[rec_idx]
        x = np.asarray(self._get_array(entry["record"])[local], dtype=np.float32)
        x = (x - self.median) / self.iqr
        y = int(self._get_array(entry["record"], labels=True)[local])
        return x.astype(np.float32, copy=False), y

    def metadata(self):
        """Row metadata in the same order as ``__getitem__``."""
        rows = []
        for entry in self.entries:
            for epoch in range(entry["n_windows"]):
                rows.append({
                    "record": entry["record"],
                    "subject": entry["subject"],
                    "epoch": epoch,
                    "split": entry["split"],
                })
        return rows


def class_counts(entries, split):
    counts = Counter()
    for entry in entries:
        if entry["split"] == split:
            for name in CLASS_NAMES:
                counts[name] += entry[f"n_{name}"]
    return counts


# ---------------------------------------------------------------------------
# Contiguous chains and K-window sequence datasets
# ---------------------------------------------------------------------------
def build_chain_breaks(cache_dir, data_root):
    """Mark windows that start a new temporally contiguous chain.

    ``M/?`` windows were dropped during preprocessing, so consecutive cache
    rows are not necessarily 30 s apart. Hypnogram annotations recreate the
    original 30 s slots; a jump in that slot sequence is a chain break.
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


def window_metadata(cache_dir, split, subjects=None):
    """Rows (record, subject, epoch, split) in feature/window order."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split: {split}")
    entries = [e for e in load_manifest(cache_dir) if e["split"] == split]
    wanted = {int(subject) for subject in subjects} if subjects is not None else None
    rows = []
    for entry in entries:
        if wanted is not None and entry["subject"] not in wanted:
            continue
        for epoch in range(entry["n_windows"]):
            rows.append({
                "record": entry["record"],
                "subject": entry["subject"],
                "epoch": epoch,
                "split": entry["split"],
            })
    return rows


def build_context_indices(cache_dir, split, breaks, context=9):
    """Return an (N, context) index map for centered K-window training.

    Indices point into the split's feature array in manifest order. At a
    chain boundary the nearest valid window is repeated, so every center has
    a fixed K-window shape without mixing windows from different nights or
    across an M/? gap.
    """
    if context < 1 or context % 2 == 0:
        raise ValueError("context must be a positive odd integer")
    half = context // 2
    offsets = np.arange(-half, half + 1, dtype=np.int64)
    entries = [e for e in load_manifest(cache_dir) if e["split"] == split]
    total = sum(entry["n_windows"] for entry in entries)
    indices = np.empty((total, context), dtype=np.int32)
    offset = 0
    for entry in entries:
        n = entry["n_windows"]
        starts_new = breaks.get(entry["record"])
        if starts_new is None or len(starts_new) != n:
            raise ValueError(f"{entry['record']}: invalid chain information")
        segment_starts = np.flatnonzero(starts_new)
        segment_ends = np.r_[segment_starts[1:], n]
        for start, end in zip(segment_starts, segment_ends):
            local = np.arange(start, end, dtype=np.int64)[:, None]
            mapped = np.clip(local + offsets[None, :], start, end - 1)
            indices[offset + start:offset + end] = mapped + offset
        offset += n
    return indices


class SleepSequenceFeatureDataset:
    """Dataset of K-window context sequences over precomputed window features."""

    def __init__(self, features_path, context_path, labels_path, metadata,
                 split, subjects=None):
        self.features = np.load(features_path, mmap_mode="r")
        self.context = np.load(context_path, mmap_mode="r")
        self.labels = np.load(labels_path, mmap_mode="r")
        self.metadata_all = metadata
        self.split = split
        wanted = {int(subject) for subject in subjects} if subjects is not None else None
        all_indices = np.arange(len(metadata), dtype=np.int64)
        if wanted is not None:
            all_indices = np.asarray(
                [i for i, row in enumerate(metadata) if row["subject"] in wanted],
                dtype=np.int64,
            )
        self.indices = all_indices
        if len(self.indices) == 0:
            extra = f" for subjects {sorted(wanted)}" if wanted is not None else ""
            raise ValueError(f"no rows in split {split!r}{extra}")
        if len(self.features) != len(metadata) or len(self.labels) != len(metadata):
            raise ValueError("feature/label/metadata length mismatch")
        if len(self.context) != len(metadata):
            raise ValueError("context/metadata length mismatch")
        if self.context.shape[1] % 2 == 0:
            raise ValueError("context length must be odd")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = int(self.indices[index])
        context = self.context[row]
        sequence = np.asarray(self.features[context], dtype=np.float32)
        return sequence, int(self.labels[row])

    def metadata(self):
        return [self.metadata_all[int(i)] for i in self.indices]


def load_sequence_feature_dataset(feature_dir, cache_dir, split, subjects=None):
    """Open one split of the saved feature/context cache as a dataset."""
    feature_dir = Path(feature_dir)
    metadata = window_metadata(cache_dir, split)
    paths = {
        "features_path": feature_dir / f"features_{split}.npy",
        "context_path": feature_dir / f"context_{split}.npy",
        "labels_path": feature_dir / f"labels_{split}.npy",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"feature cache file missing: {path}")
    return SleepSequenceFeatureDataset(
        metadata=metadata, split=split, subjects=subjects, **paths,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_band(no_filter, band):
    if no_filter:
        return None
    lo, hi = band
    if lo < 0 or hi <= lo:
        raise ValueError("--band must satisfy 0 <= low < high")
    return (float(lo), float(hi))


def main():
    parser = argparse.ArgumentParser(description="Build the Sleep-EDF cache")
    parser.add_argument("--data-root", default=None,
                        help="folder containing sleep-cassette/ and sleep-telemetry/")
    parser.add_argument("--cache-dir",
                        default=str(Path(__file__).resolve().parents[1] / "cache"))
    parser.add_argument("--study", default="SC", choices=["SC", "ST"])
    parser.add_argument("--limit-records", type=int, default=None,
                        help="only read the first N nights (smoke tests)")
    parser.add_argument("--resume", action="store_true",
                        help="reuse per-night arrays that already exist")
    parser.add_argument("--no-crop", action="store_true",
                        help="keep the full night instead of trimming end wakefulness")
    parser.add_argument("--no-filter", action="store_true",
                        help="skip the 0.3-35 Hz band-pass")
    parser.add_argument("--band", nargs=2, type=float, default=list(DEFAULT_BAND),
                        metavar=("LOW", "HIGH"))
    args = parser.parse_args()

    build_cache(
        args.data_root, args.cache_dir, study=args.study,
        limit_records=args.limit_records, resume=args.resume,
        crop_wake=not args.no_crop,
        band=_parse_band(args.no_filter, args.band),
    )


if __name__ == "__main__":
    main()
