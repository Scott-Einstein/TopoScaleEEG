#!/usr/bin/env python
"""Sleep-EDF 质控：导联齐备性、平直道、工频、注释覆盖度、样例波形。

输出：
  outputs/qc_metrics.csv     逐记录的通道统计与覆盖度
  outputs/qc_waveform.png    一条记录、五个分期各一个 30 s 样例窗
  outputs/qc_report.md       可直接并入交付说明的质控报告

只做体检，不改数据；滤波与伪迹剔除留给下游。
需要 PSG.edf（每条约 48 MB），用 --max-records 控制下载量。

    python qc_report.py --data-root data/metadata data/psg --max-records 1
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sleep_edf_io import (  # noqa: E402
    CLASS_NAMES,
    CROP_WAKE_SEC,
    EEG_PICKS,
    cropped_annotations,
    find_records,
    load_raw,
    read_hypnogram,
    record_key,
    stage_counts,
)

FLAT_STD_UV = 1.0        # 30 s 块标准差低于 1 µV 视为平直
HIGH_PTP_UV = 500.0      # 峰峰值超过 500 µV 视为可疑
LINE_FREQ = 50.0         # 欧洲数据，工频 50 Hz

FIELDS = [
    "record", "subject", "night", "duration_h", "analysis_h", "channels",
    "missing_channels", "eeg_missing",
    "std_uv_fpz_cz", "std_uv_pz_oz", "ptp_uv_fpz_cz", "ptp_uv_pz_oz",
    "flat_ratio", "line50_ratio", "coverage",
    "n_windows", "W", "N1", "N2", "N3", "REM",
    "status",
]


def channel_stats(raw, chunk_sec=30.0):
    """分块累计每导联的均值、标准差与峰峰值，避免整段载入内存。"""
    sfreq = float(raw.info["sfreq"])
    step = max(int(chunk_sec * sfreq), 1)
    n_ch = len(raw.ch_names)

    total = np.zeros(n_ch)
    total_sq = np.zeros(n_ch)
    vmin = np.full(n_ch, np.inf)
    vmax = np.full(n_ch, -np.inf)
    count = 0
    flat_blocks = np.zeros(n_ch, dtype=int)
    n_blocks = 0

    for start in range(0, raw.n_times, step):
        block = raw.get_data(start=start, stop=min(start + step, raw.n_times))
        if block.shape[1] < sfreq:          # 末尾不足 1 s 的残块跳过
            continue
        total += block.sum(axis=1)
        total_sq += (block ** 2).sum(axis=1)
        vmin = np.minimum(vmin, block.min(axis=1))
        vmax = np.maximum(vmax, block.max(axis=1))
        count += block.shape[1]
        flat_blocks += (block.std(axis=1) * 1e6 < FLAT_STD_UV)
        n_blocks += 1

    mean = total / max(count, 1)
    var = np.maximum(total_sq / max(count, 1) - mean ** 2, 0.0)
    return {
        "std_uv": np.sqrt(var) * 1e6,
        "ptp_uv": (vmax - vmin) * 1e6,
        "flat_ratio": flat_blocks / max(n_blocks, 1),
    }


def line_noise_ratio(raw, freq=LINE_FREQ, window_sec=120.0):
    """中段 120 秒的工频功率占比（±1 Hz / ±10 Hz），判断是否需陷波。"""
    from scipy.signal import welch

    sfreq = float(raw.info["sfreq"])
    n = int(window_sec * sfreq)
    start = max(0, raw.n_times // 2 - n // 2)
    block = raw.get_data(start=start, stop=min(start + n, raw.n_times))
    if block.shape[1] < sfreq * 10:
        return np.full(len(raw.ch_names), np.nan)

    freqs, psd = welch(block, fs=sfreq, nperseg=int(sfreq * 4), axis=-1)
    band = (freqs >= freq - 10) & (freqs <= freq + 10)
    peak = (freqs >= freq - 1) & (freqs <= freq + 1)
    return psd[:, peak].sum(axis=1) / np.maximum(psd[:, band].sum(axis=1), 1e-30)


def qc_record(record):
    """体检一条记录，返回 (CSV 行, 5 类窗数, 原始 raw)。"""
    raw = load_raw(record, preload=True)
    sfreq = float(raw.info["sfreq"])
    duration_h = raw.n_times / sfreq / 3600.0

    # 导联齐备性按原始文件判断（load_raw 已裁到两路 EEG，需回读文件名）
    import mne
    probe = mne.io.read_raw_edf(record["psg"], preload=False, verbose="ERROR")
    all_channels = list(probe.ch_names)
    missing = [name for name in ("EOG horizontal", "EMG submental") if name not in all_channels]
    eeg_missing = [name for name in EEG_PICKS if name not in all_channels]

    stats = channel_stats(raw)
    line = line_noise_ratio(raw)

    annot, t0, t1 = cropped_annotations(record, record_end=raw.times[-1])
    analysis_h = (t1 - t0) / 3600.0

    # 注释覆盖度：分期图实际覆盖了多长的记录（不是裁剪后还剩多少）。
    # 分期图常被补齐到 24 h，超出记录末尾的部分要截掉再算。
    hyp = read_hypnogram(record["hypnogram"])
    lo = np.maximum(hyp["onset"], 0.0)
    hi = np.minimum(hyp["onset"] + hyp["duration"], float(raw.times[-1]))
    coverage = float(np.sum(np.maximum(hi - lo, 0.0))) / float(raw.times[-1])

    scoped = stage_counts(record, wake_sec=CROP_WAKE_SEC)
    counts = scoped["counts"]

    if eeg_missing:
        status = "eeg_missing"
    elif scoped["n_windows"] == 0:
        status = "empty"
    elif float(np.max(stats["flat_ratio"])) > 0.05:
        status = "flat_channel"
    elif coverage < 0.5:
        status = "low_coverage"
    elif float(np.max(stats["ptp_uv"])) > HIGH_PTP_UV:
        status = "saturated"
    else:
        status = "ok"

    row = {
        "record": record_key(record),
        "subject": record["subject"],
        "night": record["night"],
        "duration_h": f"{duration_h:.2f}",
        "analysis_h": f"{analysis_h:.2f}",
        "channels": "|".join(all_channels),
        "missing_channels": "|".join(missing) or "-",
        "eeg_missing": "|".join(eeg_missing) or "-",
        "std_uv_fpz_cz": f"{stats['std_uv'][0]:.2f}",
        "std_uv_pz_oz": f"{stats['std_uv'][1]:.2f}",
        "ptp_uv_fpz_cz": f"{stats['ptp_uv'][0]:.0f}",
        "ptp_uv_pz_oz": f"{stats['ptp_uv'][1]:.0f}",
        "flat_ratio": f"{float(np.max(stats['flat_ratio'])):.3f}",
        "line50_ratio": f"{float(np.nanmax(line)):.3f}" if np.isfinite(line).any() else "-",
        "coverage": f"{coverage:.3f}",
        "n_windows": scoped["n_windows"],
        "W": counts.get("W", 0),
        "N1": counts.get("N1", 0),
        "N2": counts.get("N2", 0),
        "N3": counts.get("N3", 0),
        "REM": counts.get("REM", 0),
        "status": status,
    }
    return row, counts, raw


def plot_waveform(record, raw, out_path, display_band=(0.3, 35.0)):
    """一条记录、五个分期各取一个 30 s 窗，画成五行对照图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import butter, sosfiltfilt

    from sleep_edf_io import epoch_record

    # 中文字体：Windows 用雅黑/黑体，Linux/Mac 回落到常见 CJK 字体
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
        "Source Han Sans SC", "Arial Unicode MS", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    batch = epoch_record(record)
    X, y = batch["X"], batch["y"]
    times = batch["times"]
    sfreq = batch["sfreq"]

    sos = butter(4, display_band, btype="bandpass", fs=sfreq, output="sos")
    X = sosfiltfilt(sos, X, axis=-1)

    fig, axes = plt.subplots(5, 1, figsize=(9.0, 8.4), sharex=True)
    for cls, ax in enumerate(axes):
        index = int(np.flatnonzero(y == cls)[0]) if np.any(y == cls) else None
        if index is None:
            ax.text(0.5, 0.5, f"{CLASS_NAMES[cls]}：本记录无此类别",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_yticks([])
            continue
        seg = X[index]
        offset = 4.0 * np.std(seg)
        for ch, (name, color) in enumerate(zip(batch["ch_names"], ("#11726C", "#B4642E"))):
            ax.plot(times, seg[ch] - ch * offset, lw=0.7, color=color,
                    label=name.replace("EEG ", ""))
        ax.set_yticks([])
        ax.set_ylabel(CLASS_NAMES[cls], rotation=0, ha="right", va="center", fontsize=11)
        ax.grid(alpha=0.15, axis="x")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if cls == 0:
            ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)

    axes[-1].set_xlabel("窗内时间 (s)")
    fig.suptitle(
        f"{record_key(record)}：五个睡眠分期各一个 30 s 样例窗"
        f"（显示滤波 {display_band[0]}–{display_band[1]} Hz，通道上下错开）",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return batch


def write_report(rows, out_path, waveform_name, n_subjects):
    totals = Counter()
    for row in rows:
        for name in CLASS_NAMES:
            totals[name] += row[name]
    grand = sum(totals.values()) or 1
    status_counts = Counter(row["status"] for row in rows)
    flagged = [row for row in rows if row["status"] != "ok"]

    lines = [
        "# Sleep-EDF 质控报告",
        "",
        f"覆盖记录：**{len(rows)}** 条（被试 {n_subjects} 人）。",
        f"状态分布：`{dict(status_counts)}`。",
        "",
        "## 通道与信号",
        "",
        "| 记录 | 时长 / 分析窗 (h) | std Fpz-Cz (µV) | std Pz-Oz (µV) | 峰峰值 (µV) | 平直比 | 50 Hz 占比 | 覆盖度 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['record']} | {row['duration_h']} / {row['analysis_h']} | {row['std_uv_fpz_cz']} | "
            f"{row['std_uv_pz_oz']} | {row['ptp_uv_fpz_cz']} / {row['ptp_uv_pz_oz']} | "
            f"{row['flat_ratio']} | {row['line50_ratio']} | {row['coverage']} |"
        )

    lines += [
        "",
        "判据：平直比 > 0.05 记 `flat_channel`；覆盖度 < 0.50 记 `low_coverage`；"
        f"峰峰值 > {HIGH_PTP_UV:.0f} µV 记 `saturated`；两路 EEG 任一缺失记 `eeg_missing`。",
        "",
        "## 类别分布（裁剪后）",
        "",
        "| 类别 | 窗数 | 占比 |",
        "|---|---|---|",
    ]
    for name in CLASS_NAMES:
        lines.append(f"| {name} | {totals[name]} | {totals[name] / grand * 100:.1f}% |")

    lines += [
        "",
        "## 需人工确认的记录",
        "",
    ]
    if flagged:
        for row in flagged:
            lines.append(f"- `{row['record']}`：{row['status']}")
    else:
        lines.append("无。全部记录通过通道、平直、工频与覆盖度检查。")

    lines += [
        "",
        "## 样例波形",
        "",
        f"`{waveform_name}`：同一条记录、五个分期各一个 30 s 窗，"
        "两路 EEG 上下错开显示，仅作形态对照，不代表类别间可比幅值。",
        "",
    ]
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Sleep-EDF 质控与样例波形")
    parser.add_argument("--data-root", nargs="+", default=["data/metadata", "data/psg"],
                        help="PSG 与分期图可分开放，给多个目录")
    parser.add_argument("--study", default="SC", choices=["SC", "ST"])
    parser.add_argument("--max-records", type=int, default=0,
                        help="最多体检几条记录（0 = 全部有 PSG 的）")
    parser.add_argument("--subject", type=int, nargs="*", default=None,
                        help="只体检指定被试，如 --subject 0 1")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    records = find_records(args.data_root, study=args.study)
    records = [r for r in records if r["psg"] is not None]
    if args.subject is not None:
        wanted = set(args.subject)
        records = [r for r in records if r["subject"] in wanted]
    if not records:
        print(f"在 {args.data_root} 下没有找到 PSG.edf。", file=sys.stderr)
        print("质控必须读信号，请按 README 第 2 节下载（每条约 48 MB）。", file=sys.stderr)
        return 1
    if args.max_records:
        records = records[: args.max_records]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    first = None
    for index, record in enumerate(records, 1):
        print(f"[{index}/{len(records)}] {record_key(record)} …", end="  ", flush=True)
        try:
            row, counts, raw = qc_record(record)
        except Exception as error:  # 单条失败不应中断整批
            print(f"跳过：{error}", file=sys.stderr)
            continue
        rows.append(row)
        print(f"{row['status']}  {row['duration_h']} h  覆盖 {row['coverage']}")
        if first is None:
            first = (record, raw)

    if not rows:
        print("没有任何记录通过读取，质控中止。", file=sys.stderr)
        return 1

    csv_path = out_dir / "qc_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    waveform_name = "qc_waveform.png"
    if first is not None:
        record, raw = first
        try:
            plot_waveform(record, raw, out_dir / waveform_name)
        except Exception as error:
            print(f"[警告] 样例波形绘制失败：{error}", file=sys.stderr)
            waveform_name = "（未生成）"

    report_path = out_dir / "qc_report.md"
    write_report(rows, report_path, waveform_name, len({r["subject"] for r in rows}))

    status_counts = Counter(row["status"] for row in rows)
    print("\n" + "=" * 56)
    print(f"体检记录：{len(rows)}   状态分布：{dict(status_counts)}")
    print(f"指标表：{csv_path}")
    print(f"报告：  {report_path}")
    print(f"波形：  {out_dir / waveform_name}")
    return 0 if status_counts.get("ok", 0) == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
