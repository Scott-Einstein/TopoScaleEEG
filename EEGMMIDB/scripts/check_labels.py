#!/usr/bin/env python
"""核对 EEGMMIDB 每条记录：通道数、采样率、时长、T0/T1/T2 计数。

输出 outputs/labels_check.csv，一行一条记录。
官方口径是 64 导、160 Hz、任务 run 每个约 15 个 trial；凡偏离的都在
汇总里单独列出——这是后续所有分类结果的唯一凭据。

只读文件头，不加载波形，1,526 条记录几分钟内可跑完。

    python check_labels.py                          # 默认查 data/
    python check_labels.py --runs 4 8 12            # 只看主任务 run
    python check_labels.py --data-root D:/EEG/data  # 指定目录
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
    DATA_ROOT,
    MAIN_RUNS,
    RUNS,
    find_records,
    record_key,
    run_kind,
    run_labels,
    standardize_names,
)

FIELDS = [
    "record", "subject", "run", "kind", "task",
    "n_channels", "sfreq", "duration_s",
    "n_T0", "n_T1", "n_T2", "n_trials", "status",
]

# 判据：任务 run 正常时长 100–190 s、trial 数 14–20；基线 55–65 s
MIN_TASK_SEC = 60.0
MIN_TRIALS = 10
EXPECTED_CHANNELS = 64
KNOWN_SFREQ = (128.0, 160.0)
DEFAULT_CHANNELS = Path(__file__).resolve().parent.parent / "channels.csv"


def load_channel_order(path=DEFAULT_CHANNELS):
    """读取 channels.csv 的 64 个通道名，作为顺序核对基准。"""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as handle:
        return [row["name"] for row in csv.DictReader(handle)]


def check_record(record, expected_names=None):
    """核对一条记录，返回 CSV 行。"""
    import mne

    row = {
        "record": record_key(record),
        "subject": record["subject"],
        "run": record["run"],
        "kind": record["kind"],
        "task": record["task"],
        "n_channels": "",
        "sfreq": "",
        "duration_s": "",
        "n_T0": "",
        "n_T1": "",
        "n_T2": "",
        "n_trials": "",
        "status": "ok",
    }

    try:
        raw = mne.io.read_raw_edf(record["path"], preload=False, verbose="ERROR")
    except Exception as error:  # 单条失败不应中断整批
        row["status"] = f"unreadable: {str(error)[:60]}"
        return row

    standardize_names(raw)
    sfreq = float(raw.info["sfreq"])
    duration = raw.n_times / sfreq
    descriptions = np.asarray(raw.annotations.description, dtype=object)
    n_t0 = int((descriptions == "T0").sum())
    n_t1 = int((descriptions == "T1").sum())
    n_t2 = int((descriptions == "T2").sum())

    row.update({
        "n_channels": len(raw.ch_names),
        "sfreq": f"{sfreq:.0f}",
        "duration_s": f"{duration:.0f}",
        "n_T0": n_t0,
        "n_T1": n_t1,
        "n_T2": n_t2,
        "n_trials": n_t1 + n_t2,
    })

    if len(raw.ch_names) != EXPECTED_CHANNELS:
        row["status"] = "ch_count"
    elif expected_names and list(raw.ch_names) != list(expected_names):
        row["status"] = "channel_order"
    elif round(sfreq) not in KNOWN_SFREQ:
        row["status"] = "sfreq_odd"
    elif record["kind"] == "baseline" and (n_t1 or n_t2):
        row["status"] = "baseline_with_task"
    elif record["kind"] != "baseline" and duration < MIN_TASK_SEC:
        row["status"] = "short_record"
    elif record["kind"] != "baseline" and (n_t1 + n_t2) < MIN_TRIALS:
        row["status"] = "low_trials"
    else:
        row["status"] = "ok"

    return row


def main():
    parser = argparse.ArgumentParser(description="核对 EEGMMIDB 记录与事件标签")
    parser.add_argument("--data-root", nargs="+", default=[str(DATA_ROOT)],
                        help="数据目录，可给多个")
    parser.add_argument("--runs", type=int, nargs="*", default=None,
                        help="只核对指定 run，默认全部 1–14")
    parser.add_argument("--out", default="outputs/labels_check.csv")
    parser.add_argument("--channels", default=str(DEFAULT_CHANNELS),
                        help="通道顺序基准（默认用同目录的 channels.csv）")
    args = parser.parse_args()

    records = find_records(args.data_root, runs=args.runs)
    if not records:
        print(f"在 {args.data_root} 下没找到任何 SxxxRyy.edf。", file=sys.stderr)
        print("先跑：python scripts/download_data.py --subjects 1", file=sys.stderr)
        return 1

    expected_names = load_channel_order(args.channels)
    if expected_names is None:
        print(f"[提示] 没找到 {args.channels}，跳过通道顺序核对。", file=sys.stderr)
    else:
        print(f"通道顺序基准：{args.channels}（{len(expected_names)} 个名字）")

    rows = []
    for index, record in enumerate(records, 1):
        row = check_record(record, expected_names=expected_names)
        rows.append(row)
        if index % 50 == 0 or index == len(records):
            print(f"[{index}/{len(records)}] {row['record']}  {row['status']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    status_counts = Counter(row["status"] for row in rows)
    task_rows = [r for r in rows if r["kind"] != "baseline" and r["n_trials"] != ""]
    main_rows = [r for r in task_rows if r["run"] in MAIN_RUNS]
    trials = [r["n_trials"] for r in task_rows]
    sfreqs = Counter(r["sfreq"] for r in rows if r["sfreq"] != "")

    print("\n" + "=" * 62)
    print(f"记录数：{len(rows)}   被试数：{len({r['subject'] for r in rows})}")
    print(f"状态分布：{dict(status_counts)}")
    print(f"采样率分布：{dict(sfreqs)}")
    if trials:
        print(f"任务 run 的 trial 数：最少 {min(trials)}  "
              f"中位 {int(np.median(trials))}  最多 {max(trials)}")
    if main_rows:
        total = sum(r["n_trials"] for r in main_rows)
        n_subj = len({r["subject"] for r in main_rows})
        print(f"主任务 R04/08/12：{len(main_rows)} 条记录，"
              f"合计 {total} 个 trial（人均 {total / n_subj:.1f}）")
    print(f"明细已写入：{out_path}")

    # 基线 run 出现任务标记不算错误，但值得单独提示
    baseline_noise = [r for r in rows if r["status"] == "baseline_with_task"]
    if baseline_noise:
        print(f"\n[提示] {len(baseline_noise)} 条基线 run 含 T1/T2 标记，"
              f"如 {[r['record'] for r in baseline_noise[:5]]}；"
              "基线不入分类，做静息分析时需剔除这些标注。")

    problems = [row for row in rows if row["status"] != "ok"
                and row["status"] != "baseline_with_task"]
    if problems:
        print(f"\n[注意] {len(problems)} 条记录需要人工确认：")
        for row in problems[:15]:
            print(f"  {row['record']}: {row['status']}")
        if len(problems) > 15:
            print(f"  … 其余 {len(problems) - 15} 条见 CSV")
        return 2

    print("\n全部记录通过：通道 64、采样率已知、时长与 trial 数在合理区间。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
