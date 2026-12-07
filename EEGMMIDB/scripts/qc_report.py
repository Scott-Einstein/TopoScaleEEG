#!/usr/bin/env python
"""EEGMMIDB 质控：导联数、平直道、饱和、工频、trial 数与样例波形。

输出：
  outputs/qc_metrics.csv     逐记录的通道统计
  outputs/qc_waveform.png    一名被试的左手 / 右手各一个样例段
  outputs/qc_report.md       可直接并入交付说明的质控报告

只做体检，不改数据；滤波与伪迹剔除留给下游。
默认只体检主任务 run（R04/R08/R12），用 --runs 可换。

    python qc_report.py --subject 1          # 默认读 data/，只查主任务 run
    python qc_report.py --max-records 10
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eegmmidb_io import (  # noqa: E402
    CLASS_NAMES,
    DATA_ROOT,
    MAIN_RUNS,
    find_records,
    load_raw,
    record_key,
)

FLAT_STD_UV = 1.0        # 30 s 块标准差低于 1 µV 视为平直
HIGH_PTP_UV = 2000.0     # 峰峰值超过 2 mV 视为疑似饱和/削顶
LINE_FREQ = 60.0         # 数据采集于美国 Albany，工频 60 Hz

FIELDS = [
    "record", "subject", "run", "duration_s", "sfreq", "n_channels", "n_trials",
    "std_uv_mean", "std_uv_min_ch", "ptp_uv_max", "ptp_uv_max_ch",
    "flat_ratio", "line60_ratio", "status",
]


def channel_stats(raw, chunk_sec=30.0):
    """分块累计每导联的标准差与峰峰值，避免整段载入内存。"""
    sfreq = float(raw.info["sfreq"])
    step = max(int(chunk_sec * sfreq), 1)
    n_ch = len(raw.ch_names)

    total_sq = np.zeros(n_ch)
    vmin = np.full(n_ch, np.inf)
    vmax = np.full(n_ch, -np.inf)
    count = 0
    flat_blocks = np.zeros(n_ch, dtype=int)
    n_blocks = 0

    for start in range(0, raw.n_times, step):
        block = raw.get_data(start=start, stop=min(start + step, raw.n_times))
        if block.shape[1] < sfreq:
            continue
        total_sq += (block ** 2).sum(axis=1)
        vmin = np.minimum(vmin, block.min(axis=1))
        vmax = np.maximum(vmax, block.max(axis=1))
        count += block.shape[1]
        flat_blocks += (block.std(axis=1) < FLAT_STD_UV)
        n_blocks += 1

    # load_raw 已换算成 µV，这里不要再乘 1e6
    std = np.sqrt(np.maximum(total_sq / max(count, 1), 0.0))
    return {
        "std_uv": std,
        "ptp_uv": vmax - vmin,
        "flat_ratio": flat_blocks / max(n_blocks, 1),
    }


def line_noise_ratio(raw, freq=LINE_FREQ, window_sec=60.0):
    """中段 60 秒的工频功率占比（±1 Hz / ±10 Hz），判断是否需陷波。"""
    from scipy.signal import welch

    sfreq = float(raw.info["sfreq"])
    n = int(window_sec * sfreq)
    start = max(0, raw.n_times // 2 - n // 2)
    block = raw.get_data(start=start, stop=min(start + n, raw.n_times))
    if block.shape[1] < sfreq * 10:
        return np.nan

    freqs, psd = welch(block, fs=sfreq, nperseg=int(sfreq * 4), axis=-1)
    band = (freqs >= freq - 10) & (freqs <= freq + 10)
    peak = (freqs >= freq - 1) & (freqs <= freq + 1)
    ratio = psd[:, peak].sum(axis=1) / np.maximum(psd[:, band].sum(axis=1), 1e-30)
    return float(np.max(ratio))


def qc_record(record):
    """体检一条记录，返回 (CSV 行, 原始 raw)。"""
    import mne

    # 质控保留原始采样率：重采样到 100 Hz 后 Nyquist 只有 50 Hz，
    # 60 Hz 工频会被滤掉，"是否需陷波"就测不出来了。
    raw = load_raw(record, preload=True, resample=None)
    sfreq = float(raw.info["sfreq"])
    duration = raw.n_times / sfreq

    probe = mne.io.read_raw_edf(record["path"], preload=False, verbose="ERROR")
    n_channels = len(probe.ch_names)
    descriptions = np.asarray(probe.annotations.description, dtype=object)
    n_trials = int(np.isin(descriptions, ["T1", "T2"]).sum())

    # 幅值统计放在 1 Hz 高通后的副本上：原始记录含明显慢漂移，
    # 直接算峰峰值普遍超过 500 µV，会把"是否饱和"的判断废掉。
    amp = raw.copy().filter(1.0, None, fir_design="firwin", verbose="ERROR")
    stats = channel_stats(amp)
    line = line_noise_ratio(raw)
    ch_names = list(raw.ch_names)
    std, ptp = stats["std_uv"], stats["ptp_uv"]
    flat_ratio = float(np.max(stats["flat_ratio"]))

    if n_channels != 64:
        status = "ch_count"
    elif flat_ratio > 0.05:
        status = "flat_channel"
    elif float(np.max(ptp)) > HIGH_PTP_UV:
        status = "saturated"
    elif n_trials < 10:
        status = "low_trials"
    else:
        status = "ok"

    row = {
        "record": record_key(record),
        "subject": record["subject"],
        "run": record["run"],
        "duration_s": f"{duration:.0f}",
        "sfreq": f"{sfreq:.0f}",
        "n_channels": n_channels,
        "n_trials": n_trials,
        "std_uv_mean": f"{float(np.mean(std)):.1f}",
        "std_uv_min_ch": ch_names[int(np.argmin(std))],
        "ptp_uv_max": f"{float(np.max(ptp)):.0f}",
        "ptp_uv_max_ch": ch_names[int(np.argmax(ptp))],
        "flat_ratio": f"{flat_ratio:.3f}",
        "line60_ratio": f"{line:.3f}" if np.isfinite(line) else "-",
        "status": status,
    }
    return row, raw


def plot_waveform(record, out_path, display_band=(8.0, 30.0)):
    """一名被试的左手 / 右手各取一个样例段，画中央区四导对照。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import butter, sosfiltfilt

    from eegmmidb_io import epoch_record

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
        "Source Han Sans SC", "Arial Unicode MS", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    batch = epoch_record(record, filter_band=display_band)
    X, y, times = batch["X"], batch["y"], batch["times"]
    sfreq = batch["sfreq"]
    names = batch["ch_names"]
    picks = [name for name in ("C3", "Cz", "C4", "FC3", "FC4") if name in names]
    index = [names.index(name) for name in picks]

    sos = butter(4, display_band, btype="bandpass", fs=sfreq, output="sos")
    X = sosfiltfilt(sos, X, axis=-1)

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.4), sharex=True)
    colors = ("#11726C", "#B4642E", "#5B6BA8", "#8A6A2F", "#7A4E7E")
    for cls, ax in enumerate(axes, start=1):
        candidates = np.flatnonzero(y == cls)
        if len(candidates) == 0:
            ax.text(0.5, 0.5, f"{CLASS_NAMES[cls - 1]}：本记录无此类",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_yticks([])
            continue
        seg = X[candidates[0]][index]
        offset = 4.0 * np.std(seg)
        for k, (name, color) in enumerate(zip(picks, colors)):
            ax.plot(times, seg[k] - k * offset, lw=0.8, color=color, label=name)
        ax.set_yticks([])
        ax.set_ylabel(CLASS_NAMES[cls - 1], rotation=0, ha="right", va="center",
                      fontsize=10)
        ax.grid(alpha=0.15, axis="x")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if cls == 1:
            ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=len(picks))

    axes[-1].set_xlabel("提示后时间 (s)")
    fig.suptitle(
        f"{record_key(record)}：左手 / 右手运动想象各一个样例段"
        f"（显示滤波 {display_band[0]:.0f}–{display_band[1]:.0f} Hz，通道上下错开）",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return batch


def write_report(rows, out_path, waveform_name, n_subjects):
    status_counts = Counter(row["status"] for row in rows)
    flagged = [row for row in rows if row["status"] != "ok"]
    trials = [row["n_trials"] for row in rows]
    sfs = Counter(row["sfreq"] for row in rows)

    lines = [
        "# EEGMMIDB 质控报告",
        "",
        f"覆盖记录：**{len(rows)}** 条（被试 {n_subjects} 人，run {sorted({r['run'] for r in rows})}）。",
        f"状态分布：`{dict(status_counts)}`。采样率分布：`{dict(sfs)}`。",
        "",
        "## 逐记录指标",
        "",
        "| 记录 | 时长 (s) | 通道 | trial | std 均值 (µV) | 最小 std 导联 | 峰峰值最大 (µV) | 平直比 | 60 Hz 占比 | 状态 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['record']} | {row['duration_s']} | {row['n_channels']} | "
            f"{row['n_trials']} | {row['std_uv_mean']} | {row['std_uv_min_ch']} | "
            f"{row['ptp_uv_max']} | {row['flat_ratio']} | {row['line60_ratio']} | "
            f"{row['status']} |"
        )

    lines += [
        "",
        "判据：平直比 > 0.05 记 `flat_channel`；峰峰值 > "
        f"{HIGH_PTP_UV:.0f} µV 记 `saturated`；trial < 10 记 `low_trials`；"
        "通道数非 64 记 `ch_count`。",
        "",
        "## 汇总",
        "",
        f"- trial 数：最少 {min(trials)}，中位 {int(np.median(trials))}，最多 {max(trials)}",
        f"- 采样率：{dict(sfs)}（S088/S092/S100 为 128 Hz；质控在原始采样率下进行，"
        "以便测到 60 Hz 工频，下游再统一重采样到 100 Hz）",
        "",
        "## 需人工确认的记录",
        "",
    ]
    if flagged:
        for row in flagged:
            lines.append(f"- `{row['record']}`：{row['status']}")
    else:
        lines.append("无。全部记录通过通道、平直、饱和与 trial 数检查。")

    lines += [
        "",
        "## 样例波形",
        "",
        f"`{waveform_name}`：同一被试的左手 / 右手各一个样例段，"
        "取中央区 C3/Cz/C4/FC3/FC4，8–30 Hz 显示滤波，通道上下错开。"
        "仅作形态对照，不代表类别间可比幅值。",
        "",
    ]
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="EEGMMIDB 质控与样例波形")
    parser.add_argument("--data-root", nargs="+", default=[str(DATA_ROOT)])
    parser.add_argument("--runs", type=int, nargs="*", default=list(MAIN_RUNS),
                        help="体检哪些 run，默认 4 8 12")
    parser.add_argument("--subject", type=int, nargs="*", default=None,
                        help="只体检指定被试，如 --subject 1 2")
    parser.add_argument("--max-records", type=int, default=0,
                        help="最多体检几条记录（0 = 全部）")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    records = find_records(args.data_root, subjects=args.subject, runs=args.runs)
    if not records:
        print(f"在 {args.data_root} 下没有找到指定 run 的记录。", file=sys.stderr)
        print("先跑：python scripts/download_data.py --subjects 1", file=sys.stderr)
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
            row, raw = qc_record(record)
        except Exception as error:  # 单条失败不应中断整批
            print(f"跳过：{error}", file=sys.stderr)
            continue
        rows.append(row)
        print(f"{row['status']}  {row['duration_s']} s  trial {row['n_trials']}")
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
        try:
            plot_waveform(first[0], out_dir / waveform_name)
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
