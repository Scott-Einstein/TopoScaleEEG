#!/usr/bin/env python
"""Sleep-EDF Expanded（PhysioNet sleep-edfx v1.0.0）最小读取器。

只做四件事：配对 PSG 与 Hypnogram、读信号、读分期注释、按 30 s 窗切分。
不做滤波、不做重参考、不做跨数据集导联对齐——那些属于后续分工。

命名规则（前 7 位是配对键，第 8 位 PSG 恒为 0、Hypnogram 为技师编号）：
    SC4 <ss> <N> <批次> 0        -PSG.edf
    SC4 <ss> <N> <批次> <技师>   -Hypnogram.edf
    ST7 <ss> <N> <批次> 0        -PSG.edf

用法：
    python sleep_edf_io.py --data-root data/metadata
    python sleep_edf_io.py --data-root data/psg --epoch
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# ---- 分期标签：8 种原始标记 -> 5 类（编号 0-4，与 README 4.2 一致）----
LABEL_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,   # R&K 的 3、4 合并为 N3
    "Sleep stage R": 4,
}
CLASS_NAMES = ("W", "N1", "N2", "N3", "REM")
EVENT_ID = {name: index for index, name in enumerate(CLASS_NAMES)}

# 不是类别、必须整窗剔除的标记
EXCLUDED = {"Movement time": "M", "Sleep stage ?": "?"}

# 真正的睡眠段（不含 W、M、?），用于确定首末睡眠边界
SLEEP_DESCRIPTIONS = (
    "Sleep stage 1", "Sleep stage 2", "Sleep stage 3", "Sleep stage 4", "Sleep stage R",
)

# 两路双极 EEG，已是 Fpz-Cz / Pz-Oz 导出，不可再 set_eeg_reference
EEG_PICKS = ("EEG Fpz-Cz", "EEG Pz-Oz")

EPOCH_SEC = 30.0        # R&K 判读窗长
CROP_WAKE_SEC = 30 * 60  # 首末各保留至多 30 min 清醒

_PREFIX = {"SC4": "SC", "ST7": "ST"}
_PSG_RE = re.compile(r"^(SC4|ST7)(\d{2})(\d)([A-Z])0-PSG\.edf$", re.IGNORECASE)
_HYP_RE = re.compile(r"^(SC4|ST7)(\d{2})(\d)([A-Z])[A-Z]-Hypnogram\.edf$", re.IGNORECASE)


def find_records(roots, study=None):
    """扫描若干目录，把 PSG 与 Hypnogram 按前 7 位配成一条记录。

    roots 可以是单个路径或列表；PSG 与 Hypnogram 允许分散在不同目录
    （例如分期图在 data/metadata、信号在 data/psg），也兼容解压后的
    sleep-cassette/ 与 sleep-telemetry/ 子目录。
    """
    if isinstance(roots, (str, Path)):
        roots = [roots]

    found = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.edf")):
            match = _PSG_RE.match(path.name)
            kind = "psg"
            if match is None:
                match = _HYP_RE.match(path.name)
                kind = "hypnogram"
            if match is None:
                continue

            code = _PREFIX[match.group(1).upper()]
            if study and code != study.upper():
                continue

            key = (code, int(match.group(2)), int(match.group(3)), match.group(4).upper())
            record = found.setdefault(key, {
                "study": code,
                "subject": int(match.group(2)),
                "night": int(match.group(3)),
                "batch": match.group(4).upper(),
                "psg": None,
                "hypnogram": None,
            })
            record[kind] = path

    return sorted(found.values(), key=lambda r: (r["study"], r["subject"], r["night"]))


def record_key(record):
    """记录的唯一标识，如 SC04-1E（被试 4、第 1 夜、批次 E）。"""
    return f"{record['study']}{record['subject']:02d}-{record['night']}{record['batch']}"


def read_hypnogram(path):
    """读取 Hypnogram.edf 的分期注释，返回 onset / duration / description。"""
    import mne

    annot = mne.read_annotations(path)
    return {
        "onset": np.asarray(annot.onset, dtype=float),
        "duration": np.asarray(annot.duration, dtype=float),
        "description": np.asarray(annot.description, dtype=object),
    }


def crop_window(onset, duration, description, wake_sec=CROP_WAKE_SEC):
    """首末各只保留至多 wake_sec 秒清醒，返回 (t0, t1)。

    边界取"首个真正的睡眠窗"和"末个真正的睡眠窗"，而不是首尾注释：
    记录从傍晚开始、判读从关灯开始，首尾的 W 可以长达数小时。

    注意：同一分期的连续窗在 Hypnogram 里是**合并成一条长注释**的
    （一条 W 可能覆盖 8 小时），所以不能按注释条数估算窗数。
    另外 `Sleep stage ?` 是未评分、`Movement time` 是体动，二者都不能
    当作睡眠边界，否则会把整段尾部清醒一起圈进来。
    """
    mask = np.array([desc in SLEEP_DESCRIPTIONS for desc in description])
    if not mask.any():
        return 0.0, float((onset + duration).max()) if len(onset) else 0.0
    t0 = max(0.0, float(onset[mask].min()) - wake_sec)
    t1 = float((onset + duration)[mask].max()) + wake_sec
    return t0, t1


def cropped_annotations(record, record_end=None, wake_sec=CROP_WAKE_SEC):
    """返回裁剪后的 Annotations 对象与裁剪区间 (t0, t1)。

    record_end 给定时（读得到 PSG 长度）会把 t1 夹到记录末尾，
    否则 t1 可能超出文件长度。
    """
    import mne

    if record["hypnogram"] is None:
        raise FileNotFoundError(f"{record_key(record)} 没有 Hypnogram.edf")

    annot = mne.read_annotations(record["hypnogram"])
    hyp = read_hypnogram(record["hypnogram"])
    t0, t1 = crop_window(hyp["onset"], hyp["duration"], hyp["description"], wake_sec)
    if record_end is not None:
        t1 = min(t1, float(record_end))
    if t1 <= t0:
        raise ValueError(f"{record_key(record)} 的裁剪区间为空：[{t0:.0f}, {t1:.0f}]")

    annot.crop(tmin=t0, tmax=t1, emit_warning=False)
    return annot, t0, t1


def load_raw(record, preload=False, picks=EEG_PICKS):
    """读取 PSG，只留两路 EEG。原始单位 V，取数后需 ×1e6 得 µV。"""
    import mne

    if record["psg"] is None:
        raise FileNotFoundError(
            f"{record_key(record)} 没有 PSG.edf，只有分期图。"
            "读信号需先下载对应的 *-PSG.edf。"
        )

    try:
        raw = mne.io.read_raw_edf(
            record["psg"], preload=preload,
            stim_channel="Event marker", verbose="ERROR",
        )
    except (ValueError, RuntimeError):
        raw = mne.io.read_raw_edf(record["psg"], preload=preload, verbose="ERROR")

    missing = [name for name in picks if name not in raw.ch_names]
    if missing:
        raise ValueError(
            f"{record_key(record)} 缺少导联 {missing}；实际导联：{raw.ch_names}"
        )

    raw.pick(list(picks))
    return raw


def stage_counts(record, wake_sec=None):
    """按分期图统计 5 类窗数与被剔除的 M / ? 窗数，无需读信号。

    wake_sec 给定时只统计裁剪区间内的窗（与切窗口径一致）；
    否则统计整份分期图。
    """
    hyp = read_hypnogram(record["hypnogram"])
    onset, duration, description = hyp["onset"], hyp["duration"], hyp["description"]

    if wake_sec is not None:
        t0, t1 = crop_window(onset, duration, description, wake_sec)
    else:
        t0, t1 = 0.0, float((onset + duration).max()) if len(onset) else 0.0

    counts = Counter({name: 0 for name in CLASS_NAMES})
    excluded = Counter()
    unknown = Counter()

    for desc, start, dur in zip(description, onset, duration):
        # 与 [t0, t1) 求交，跨边界的注释按重叠时长折算窗数；
        # 合并注释可能长达数小时，直接按整段计会严重高估。
        lo = max(float(start), t0)
        hi = min(float(start + dur), t1)
        if hi <= lo:
            continue
        n = max(int(round((hi - lo) / EPOCH_SEC)), 1)

        if desc in LABEL_MAP:
            counts[CLASS_NAMES[LABEL_MAP[desc]]] += n
        elif desc in EXCLUDED:
            excluded[EXCLUDED[desc]] += n
        else:
            unknown[desc] += n

    return {
        "counts": dict(counts),
        "excluded": dict(excluded),
        "unknown": dict(unknown),
        "n_windows": int(sum(counts.values())),
        "n_excluded": int(sum(excluded.values()) + sum(unknown.values())),
        "hours": float(sum(counts.values()) * EPOCH_SEC / 3600.0),
    }


def epoch_record(record, crop_wake=True, preload=True):
    """切出 30 s 窗，返回 X（µV）、y（0-4）与元信息。

    X 形状 (n_epochs, 2, 3000)，y 与 CLASS_NAMES 对应。
    M 与 ? 不在 LABEL_MAP 里，events_from_annotations 会自动排除。

    注意：这里**不裁剪 raw**，只裁剪注释。raw.crop(tmin>0) 会把 first_time
    推到 t0，而注释的 onset 仍是绝对秒数，两者叠加会让事件落到数据范围之外、
    一个窗都切不出来。让 Epochs 自己按事件时间取段即可。
    """
    import mne

    raw = load_raw(record, preload=preload)
    sfreq = float(raw.info["sfreq"])

    if crop_wake:
        annot, t0, t1 = cropped_annotations(record, record_end=raw.times[-1])
    else:
        annot = mne.read_annotations(record["hypnogram"])
        t0, t1 = 0.0, float(raw.times[-1])

    raw.set_annotations(annot, emit_warning=False)

    events, _ = mne.events_from_annotations(
        raw, event_id=LABEL_MAP, chunk_duration=EPOCH_SEC, verbose="ERROR",
    )
    if len(events) == 0:
        raise ValueError(f"{record_key(record)} 没有可用分期窗")

    epochs = mne.Epochs(
        raw, events, event_id=EVENT_ID,
        tmin=0.0, tmax=EPOCH_SEC - 1.0 / sfreq,
        baseline=None, preload=True, verbose="ERROR",
    )

    return {
        "X": epochs.get_data(copy=True) * 1e6,
        "y": epochs.events[:, -1],
        "ch_names": list(epochs.ch_names),
        "sfreq": sfreq,
        "times": epochs.times,
        "t0": t0,
        "t1": t1,
    }


def dataset_summary(roots, study=None):
    """统计记录数、被试数、夜晚数与缺失情况，用于快速自检。"""
    records = find_records(roots, study=study)
    subjects = sorted({r["subject"] for r in records})
    per_subject = Counter(r["subject"] for r in records)
    return {
        "records": records,
        "n_records": len(records),
        "subjects": subjects,
        "n_subjects": len(subjects),
        "single_night": sorted(s for s, n in per_subject.items() if n == 1),
        "n_psg": sum(1 for r in records if r["psg"] is not None),
        "n_hypnogram": sum(1 for r in records if r["hypnogram"] is not None),
    }


def main():
    parser = argparse.ArgumentParser(description="Sleep-EDF 读取器自检")
    parser.add_argument("--data-root", nargs="+", default=["data/metadata"],
                        help="数据目录，可给多个（如 metadata 与 psg 分开放）")
    parser.add_argument("--study", default=None, choices=["SC", "ST"],
                        help="只统计某个子研究")
    parser.add_argument("--epoch", action="store_true", help="试切一条记录，打印张量形状")
    args = parser.parse_args()

    info = dataset_summary(args.data_root, study=args.study)
    if info["n_records"] == 0:
        print(f"在 {args.data_root} 下没找到任何记录。", file=sys.stderr)
        print("先跑 fetch_metadata.py 拉分期图，或按 README 第 2 节下载整包。",
              file=sys.stderr)
        return 1

    print(f"记录数：{info['n_records']}  （PSG {info['n_psg']} / 分期图 {info['n_hypnogram']}）")
    print(f"被试数：{info['n_subjects']}  编号 {info['subjects'][0]}–{info['subjects'][-1]}")
    print(f"只有一夜的被试：{info['single_night'] or '无'}")

    if args.epoch:
        target = next((r for r in info["records"] if r["psg"]), None)
        if target is None:
            print("\n[提示] 当前目录没有 PSG.edf，跳过切窗自检。", file=sys.stderr)
            return 0
        batch = epoch_record(target)
        print(f"\n示例 {record_key(target)}：X={batch['X'].shape}，"
              f"y={np.bincount(batch['y'], minlength=5)}，"
              f"导联={batch['ch_names']}，fs={batch['sfreq']:.0f} Hz")
        print(f"裁剪区间 [{batch['t0']:.0f}, {batch['t1']:.0f}] s，"
              f"即 {batch['t1'] / 3600:.2f} 小时")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
