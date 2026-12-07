#!/usr/bin/env python
"""OpenBMI 质控：坏导、平直道、工频干扰与样例波形。

输出：
  outputs/qc_metrics.csv     逐 run × 逐导联的统计量
  outputs/qc_waveform.png    一个 run 的 10 秒样例波形
  outputs/qc_report.md       可直接并入交付说明的质控报告

只做体检，不改数据；滤波与伪迹剔除留给下游。
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openbmi_io import find_runs, load_raw, read_events  # noqa: E402

FLAT_STD_UV = 1.0          # 标准差低于 1 µV 视为平直道
HIGH_PTP_UV = 500.0        # 峰峰值超过 500 µV 视为可疑
LINE_FREQ = 60.0           # 韩国工频 60 Hz


def channel_stats(raw, chunk_sec=30.0):
    """分块累计每导联的均值、标准差与峰峰值，避免整段载入内存。"""
    sfreq = float(raw.info["sfreq"])
    n_times = raw.n_times
    step = max(int(chunk_sec * sfreq), 1)

    total = np.zeros(len(raw.ch_names))
    total_sq = np.zeros(len(raw.ch_names))
    vmin = np.full(len(raw.ch_names), np.inf)
    vmax = np.full(len(raw.ch_names), -np.inf)
    count = 0

    for start in range(0, n_times, step):
        block = raw.get_data(start=start, stop=min(start + step, n_times))
        total += block.sum(axis=1)
        total_sq += (block ** 2).sum(axis=1)
        vmin = np.minimum(vmin, block.min(axis=1))
        vmax = np.maximum(vmax, block.max(axis=1))
        count += block.shape[1]

    mean = total / max(count, 1)
    var = np.maximum(total_sq / max(count, 1) - mean ** 2, 0.0)
    return {
        "mean": mean,
        "std": np.sqrt(var),
        "ptp": vmax - vmin,
        "duration_min": n_times / sfreq / 60.0,
    }


def line_noise_ratio(raw, freq=LINE_FREQ, window_sec=60.0):
    """中段 60 秒的工频功率占比（±1 Hz / ±10 Hz），用于判断陷波必要性。"""
    from scipy.signal import welch

    sfreq = float(raw.info["sfreq"])
    n = int(window_sec * sfreq)
    start = max(0, raw.n_times // 2 - n // 2)
    block = raw.get_data(start=start, stop=min(start + n, raw.n_times))
    if block.shape[1] < sfreq * 4:
        return np.full(len(raw.ch_names), np.nan)

    freqs, psd = welch(block, fs=sfreq, nperseg=int(sfreq * 2), axis=-1)
    band = (freqs >= freq - 10) & (freqs <= freq + 10)
    peak = (freqs >= freq - 1) & (freqs <= freq + 1)
    return psd[:, peak].sum(axis=1) / np.maximum(psd[:, band].sum(axis=1), 1e-30)


def pick_example_channels(ch_names, n_eeg=6, n_emg=4):
    preferred = ["C3", "Cz", "C4", "O1", "Pz", "Fz"]
    eeg = [name for name in preferred if name in ch_names]
    eeg += [name for name in ch_names if name not in eeg and not name.upper().startswith("EMG")]
    emg = [name for name in ch_names if name.upper().startswith("EMG")][:n_emg]
    return eeg[:n_eeg] + emg


def plot_waveform(raw, ch_names, out_path, title, seconds=10.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sfreq = float(raw.info["sfreq"])
    n = int(seconds * sfreq)
    start = max(0, raw.n_times // 2 - n // 2)
    picks = [raw.ch_names.index(name) for name in ch_names]
    data = raw.get_data(start=start, stop=min(start + n, raw.n_times), picks=picks)
    times = np.arange(data.shape[1]) / sfreq

    fig, axes = plt.subplots(len(picks), 1, figsize=(9, 1.05 * len(picks)), sharex=True)
    axes = np.atleast_1d(axes)
    for axis, name, signal in zip(axes, ch_names, data):
        axis.plot(times, signal * 1e6, linewidth=0.6, color="#2b6cb0")
        axis.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=0.25, linewidth=0.4)
    axes[-1].set_xlabel("Time (s)", fontsize=8)
    axes[0].set_title(f"{title}  raw waveform (unfiltered)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="OpenBMI 质控")
    parser.add_argument("--data-root", default="data/nm000338")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--max-subjects", type=int, default=3, help="抽查被试数（默认 3）")
    parser.add_argument("--acq", default="train", help="只检查该阶段（默认 train）")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    try:
        runs = find_runs(args.data_root, acq=[args.acq])
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    if not runs:
        print(f"在 {args.data_root} 下没找到 acq-{args.acq} 的 run。", file=sys.stderr)
        return 1

    subjects = sorted({run["subject"] for run in runs})[: max(args.max_subjects, 1)]
    runs = [run for run in runs if run["subject"] in subjects]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    flat_counter = defaultdict(int)
    high_counter = defaultdict(int)
    line_values = []
    durations = []
    example = None

    for index, run in enumerate(runs, 1):
        tag = f"sub-{run['subject']} ses-{run['session']} acq-{run['acq']}"
        print(f"[{index}/{len(runs)}] {tag}", flush=True)
        raw = load_raw(run, preload=False)
        stats = channel_stats(raw)
        ratio = line_noise_ratio(raw)

        events = read_events(run["events"])
        n_trials = int(events["onset"].size)

        for channel_index, name in enumerate(raw.ch_names):
            std_uv = float(stats["std"][channel_index] * 1e6)
            ptp_uv = float(stats["ptp"][channel_index] * 1e6)
            flags = []
            if std_uv < FLAT_STD_UV:
                flags.append("flat")
                flat_counter[name] += 1
            if ptp_uv > HIGH_PTP_UV:
                flags.append("high_ptp")
                high_counter[name] += 1
            rows.append(
                {
                    "subject": run["subject"],
                    "session": run["session"],
                    "acq": run["acq"],
                    "run": run["run"],
                    "channel": name,
                    "std_uv": round(std_uv, 2),
                    "ptp_uv": round(ptp_uv, 1),
                    "line60_ratio": round(float(ratio[channel_index]), 4) if np.isfinite(ratio[channel_index]) else "",
                    "n_trials": n_trials,
                    "flags": "|".join(flags),
                }
            )

        durations.append(stats["duration_min"])
        line_values.extend(ratio[np.isfinite(ratio)].tolist())
        if example is None:
            example = (raw, pick_example_channels(raw.ch_names), tag)

    metrics_path = out_dir / "qc_metrics.csv"
    with open(metrics_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    waveform_path = out_dir / "qc_waveform.png"
    if example is not None and not args.no_plot:
        plot_waveform(example[0], example[1], waveform_path, example[2])

    line_median = float(np.median(line_values)) if line_values else float("nan")
    bad_channels = sorted(flat_counter, key=lambda name: -flat_counter[name])

    report = [
        "# OpenBMI 质控报告",
        "",
        f"- 数据根：`{args.data_root}`",
        f"- 抽查范围：`acq-{args.acq}`，被试 {len(subjects)} 人，run {len(runs)} 个",
        f"- 单人时长：{min(durations):.1f}–{max(durations):.1f} 分钟",
        f"- 导联数：{len(set(row['channel'] for row in rows))}（应为 62 EEG + 4 EMG）",
        "",
        "## 结论",
        "",
        f"- 平直道：{len(flat_counter)} 个导联在至少一个 run 中标准差 < {FLAT_STD_UV} µV"
        + (f"（{', '.join(f'{c}×{n}' for c, n in bad_channels[:10])}）" if flat_counter else "，未发现"),
        f"- 高幅导联：{len(high_counter)} 个导联峰峰值 > {HIGH_PTP_UV} µV"
        + ("（多为漂移或运动伪迹，需在下游剔除或标注）" if high_counter else "，未发现"),
        f"- 工频：60 Hz 功率占比中位数 {line_median:.3f}（1 表示该频段全被工频占据，接近 0 表示干净）",
        f"- 逐导联明细见 `qc_metrics.csv`，样例波形见 `qc_waveform.png`",
        "",
        "## 需要注意",
        "",
        "- 原始研究报告该队列 MI 平均准确率 71.1%、BCI 文盲率 53.7%，"
        "下游出现个别被试接近随机水平属预期现象，不应按数据读取错误处理。",
        "- 本报告只做体检，未做滤波与伪迹剔除；陷波与带通参数由下游统一决定。",
    ]
    if example is not None and not args.no_plot:
        report.append("")
        report.append(f"![样例波形]({waveform_path.name})")

    report_path = out_dir / "qc_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\n" + "=" * 56)
    print(f"平直道导联：{len(flat_counter)}   高幅导联：{len(high_counter)}   "
          f"60 Hz 占比中位数：{line_median:.3f}")
    print(f"明细：{metrics_path}")
    print(f"报告：{report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
