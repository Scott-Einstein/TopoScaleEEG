#!/usr/bin/env python
"""OpenBMI（NEMAR nm000338）最小读取器。

只做三件事：找到 BIDS 下的 run、按 channels.tsv 校正导联名、按 events.tsv 切窗。
不做滤波、不降采样、不做跨数据集导联对齐——那些属于后续分工。

数据目录形如：
    nm000338/sub-1/ses-1/eeg/sub-1_ses-1_task-imagery_acq-train_run-1_eeg.bdf
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

# 实测 216 个 events.tsv 全部一致：left_hand = 1，right_hand = 2
CLASSES = ("left_hand", "right_hand")
DEFAULT_VALUE_MAP = {1: "left_hand", 2: "right_hand"}

_PATTERNS = {
    "subject": re.compile(r"sub-(\d+)"),
    "session": re.compile(r"ses-(\d+)"),
    "acq": re.compile(r"acq-([A-Za-z]+)"),
    "run": re.compile(r"run-(\d+)"),
}

# 信号文件的候选后缀，按优先级排列
SIGNAL_SUFFIXES = (".bdf", ".edf", ".fif", ".set")


def _grab(key: str, name: str):
    match = _PATTERNS[key].search(name)
    return match.group(1) if match else None


def find_runs(root, subject=None, session=None, acq=None, metadata_only=False):
    """扫描 BIDS 目录，返回 run 描述列表（按被试、会话、阶段排序）。

    metadata_only=True 时只认 *_events.tsv，用于没下信号文件也能做核对。
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"数据根目录不存在：{root}\n"
            "请先按 README「如何获取」下载，或用 --data-root 指向实际位置。"
        )

    runs = []
    pattern = "*_events.tsv" if metadata_only else "*_eeg.*"
    for path in root.glob(f"sub-*/ses-*/eeg/{pattern}"):
        if metadata_only:
            stem = path.name[: -len("_events.tsv")]
            eeg_path = None
            events_path = path
            channels_path = path.with_name(stem + "_channels.tsv")
            events_json_path = path.with_name(stem + "_events.json")
        else:
            if path.suffix.lower() not in SIGNAL_SUFFIXES:
                continue
            stem = path.name[: -len(path.suffix)]
            if stem.endswith("_eeg"):
                stem = stem[: -len("_eeg")]
            eeg_path = path
            events_path = path.with_name(stem + "_events.tsv")
            channels_path = path.with_name(stem + "_channels.tsv")
            events_json_path = path.with_name(stem + "_events.json")

        desc = {
            "subject": int(_grab("subject", stem)),
            "session": int(_grab("session", stem)),
            "acq": (_grab("acq", stem) or "unknown").lower(),
            "run": int(_grab("run", stem) or 0),
            "eeg": eeg_path,
            "events": events_path,
            "channels": channels_path,
            "events_json": events_json_path,
        }
        runs.append(desc)

    if subject is not None:
        wanted = {int(s) for s in subject}
        runs = [r for r in runs if r["subject"] in wanted]
    if session is not None:
        wanted = {int(s) for s in session}
        runs = [r for r in runs if r["session"] in wanted]
    if acq is not None:
        wanted = {a.lower() for a in acq}
        runs = [r for r in runs if r["acq"] in wanted]

    return sorted(runs, key=lambda r: (r["subject"], r["session"], r["acq"], r["run"]))


def read_events(events_path, value_map=None):
    """读取 BIDS 事件表，返回 onset / label / value 三个数组。

    标签优先取 trial_type 列；该列缺失时按 value 编码映射。
    非目标类别（rest、n/a 等）会被剔除。
    """
    events_path = Path(events_path)
    if not events_path.exists():
        raise FileNotFoundError(f"事件表不存在：{events_path}")

    mapping = dict(value_map or DEFAULT_VALUE_MAP)
    with open(events_path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        return {"onset": np.empty(0), "label": np.empty(0, dtype=object), "value": np.empty(0)}

    columns = set(rows[0].keys())
    label_col = "trial_type" if "trial_type" in columns else ("value" if "value" in columns else None)
    if label_col is None:
        raise ValueError(f"{events_path.name} 里既没有 trial_type 也没有 value 列")

    onsets, labels, values = [], [], []
    for row in rows:
        raw = (row.get(label_col) or "").strip()
        if not raw:
            continue
        if label_col == "trial_type":
            label = raw.lower()
            try:
                value = int(float(row["value"])) if row.get("value") not in (None, "") else np.nan
            except ValueError:
                value = np.nan
        else:
            try:
                value = int(float(raw))
            except ValueError:
                continue
            label = mapping.get(value)
        if label not in CLASSES:
            continue
        onsets.append(float(row["onset"]))
        labels.append(label)
        values.append(value)

    return {
        "onset": np.asarray(onsets, dtype=float),
        "label": np.asarray(labels, dtype=object),
        "value": np.asarray(values, dtype=float),
    }


def _channel_names(channels_path):
    """从 channels.tsv 读出权威导联名（按行序）。"""
    channels_path = Path(channels_path)
    if not channels_path.exists():
        return None
    with open(channels_path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    names = [row["name"].strip() for row in rows if row.get("name")]
    return names or None


def _check_bdf_size(path):
    """Check record alignment before MNE decodes BDF annotation channels."""
    with path.open("rb") as handle:
        header = handle.read(256)
        try:
            header_size = int(header[184:192])
            records = int(header[236:244])
            channels = int(header[252:256])
            # The per-channel sample counts follow 216 bytes of fields per channel.
            handle.seek(256 + 216 * channels)
            samples = sum(int(handle.read(8)) for _ in range(channels))
        except ValueError as exc:
            raise ValueError(f"BDF 文件头不完整或格式错误：{path}") from exc
    if records == -1:  # Unknown record count is allowed by the format.
        return
    expected = header_size + records * samples * 3  # 24-bit samples, including annotations
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(
            f"BDF 文件大小异常：{path}，文件头预计 {expected} 字节，实际 {actual} 字节。"
            "请核对下载文件的 SHA-256 或重新下载该记录。"
        )


def load_raw(run, preload=False):
    """读取一个 run 的原始连续数据，并按 channels.tsv 校正导联名。"""
    import mne

    if run.get("eeg") is None:
        raise FileNotFoundError(
            f"sub-{run['subject']} ses-{run['session']} acq-{run['acq']} 没有信号文件，"
            "只有元数据。切窗需要先下载对应的 *_eeg.bdf。"
        )
    path = Path(run["eeg"])
    suffix = path.suffix.lower()
    if suffix == ".bdf":
        _check_bdf_size(path)
        raw = mne.io.read_raw_bdf(path, preload=preload, verbose="ERROR")
    elif suffix == ".edf":
        raw = mne.io.read_raw_edf(path, preload=preload, verbose="ERROR")
    elif suffix == ".fif":
        raw = mne.io.read_raw_fif(path, preload=preload, verbose="ERROR")
    elif suffix == ".set":
        raw = mne.io.read_raw_eeglab(path, preload=preload, verbose="ERROR")
    else:
        raise ValueError(f"不支持的信号格式：{path.name}")

    names = _channel_names(run["channels"])
    if names is None:
        print(f"  [警告] 缺少 {Path(run['channels']).name}，沿用 BDF 内嵌导联名", file=sys.stderr)
        return raw
    if len(names) != len(raw.ch_names):
        print(
            f"  [警告] {path.name}：channels.tsv 有 {len(names)} 个导联，"
            f"信号里有 {len(raw.ch_names)} 个，跳过改名",
            file=sys.stderr,
        )
        return raw

    raw.rename_channels({old: new for old, new in zip(raw.ch_names, names)})
    emg = [name for name in names if name.upper().startswith("EMG")]
    if emg:
        raw.set_channel_types({name: "emg" for name in emg}, verbose="ERROR")
    return raw


def epoch_run(run, tmin=1.0, tmax=3.0, picks="eeg", preload=True):
    """按事件切窗，返回 (X, y, ch_names, sfreq, times, n_dropped)。

    y 为 0/1，对应 CLASSES 的顺序（0 = left_hand，1 = right_hand）。
    """
    import mne

    raw = load_raw(run, preload=preload)
    events = read_events(run["events"])
    if events["onset"].size == 0:
        raise ValueError(f"{Path(run['events']).name} 里没有可用 trial")

    sfreq = float(raw.info["sfreq"])
    samples = np.round(events["onset"] * sfreq).astype(int)
    codes = np.array([CLASSES.index(label) + 1 for label in events["label"]])
    mne_events = np.column_stack([samples, np.zeros_like(samples), codes])
    event_id = {label: index + 1 for index, label in enumerate(CLASSES)}

    epochs = mne.Epochs(
        raw,
        mne_events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        picks=picks,
        preload=True,
        verbose="ERROR",
    )
    n_dropped = len(events["label"]) - len(epochs)
    if n_dropped:
        print(f"  [提示] {Path(run['eeg']).name} 丢弃 {n_dropped} 个越界 trial", file=sys.stderr)

    X = epochs.get_data(copy=True)
    y = epochs.events[:, 2] - 1
    return {
        "X": X,
        "y": y,
        "ch_names": list(epochs.ch_names),
        "sfreq": sfreq,
        "times": epochs.times,
        "n_dropped": n_dropped,
    }


def dataset_summary(root):
    """统计被试 / 会话 / 阶段分布，用于快速自检。"""
    runs = find_runs(root)
    subjects = sorted({r["subject"] for r in runs})
    sessions = sorted({r["session"] for r in runs})
    acq = sorted({r["acq"] for r in runs})
    per_subject = {s: sum(1 for r in runs if r["subject"] == s) for s in subjects}
    return {
        "n_runs": len(runs),
        "subjects": subjects,
        "sessions": sessions,
        "acq": acq,
        "runs_per_subject": per_subject,
    }


def main():
    parser = argparse.ArgumentParser(description="OpenBMI 读取器自检")
    parser.add_argument("--data-root", default="data/nm000338", help="BIDS 数据根目录")
    parser.add_argument("--epoch", action="store_true", help="额外试切一个 run，打印张量形状")
    args = parser.parse_args()

    try:
        info = dataset_summary(args.data_root)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1

    print(f"run 总数：{info['n_runs']}")
    print(f"被试数：{len(info['subjects'])}（sub-{info['subjects'][0]} … sub-{info['subjects'][-1]}）")
    print(f"会话：{info['sessions']}")
    print(f"阶段：{info['acq']}")
    counts = sorted(set(info["runs_per_subject"].values()))
    print(f"每人 run 数：{counts}")

    if args.epoch and info["n_runs"]:
        first = find_runs(args.data_root, acq=["train"])[0]
        batch = epoch_run(first, tmin=1.0, tmax=3.0)
        print(
            f"\n示例 {Path(first['eeg']).name}：X={batch['X'].shape}，"
            f"y={np.bincount(batch['y'], minlength=2)}，"
            f"导联={len(batch['ch_names'])}，fs={batch['sfreq']:.0f} Hz"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
