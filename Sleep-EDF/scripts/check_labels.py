#!/usr/bin/env python
"""核对 Sleep-EDF 分期标签：逐记录统计 8 种原始标记与 5 类窗数。

输出 outputs/labels_check.csv，一行一条记录。
任何一处描述越界、或某个类别整份记录缺失，都会在汇总里单独列出——
这是后续所有分期结果的唯一凭据。

    python check_labels.py --data-root data/metadata --metadata-only
    python check_labels.py --data-root data/psg            # 有 PSG 时额外核对记录长度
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
    EPOCH_SEC,
    EXCLUDED,
    LABEL_MAP,
    find_records,
    record_key,
    read_hypnogram,
    stage_counts,
)

FIELDS = [
    "record", "study", "subject", "night", "batch",
    "n_windows", "W", "N1", "N2", "N3", "REM",
    "n_M", "n_unscored", "hours_scored", "analysis_ratio",
    "status",
]


def check_record(record, crop_wake=True, record_hours=None):
    """核对一条记录的分期标签，返回 CSV 行。"""
    hyp = read_hypnogram(record["hypnogram"])
    descriptions = set(hyp["description"].tolist())

    # 整份记录（不裁剪）的统计，用于覆盖度
    full = stage_counts(record)
    # 与切窗口径一致的统计（首末各留至多 30 min 清醒）
    scoped = stage_counts(record, wake_sec=CROP_WAKE_SEC) if crop_wake else full

    counts = scoped["counts"]
    unknown = full["unknown"]
    coverage = ""
    if record_hours:
        coverage = f"{scoped['hours'] / record_hours:.3f}"

    if scoped["n_windows"] == 0:
        status = "empty"
    elif unknown:
        status = "unknown_desc"
    elif descriptions - set(LABEL_MAP) - set(EXCLUDED):
        status = "unexpected_desc"
    else:
        missing = [name for name in CLASS_NAMES if counts.get(name, 0) == 0]
        if missing:
            status = "missing_" + "_".join(name.lower() for name in missing)
        elif counts["N1"] / scoped["n_windows"] < 0.01:
            status = "rare_n1"
        else:
            status = "ok"

    return {
        "record": record_key(record),
        "study": record["study"],
        "subject": record["subject"],
        "night": record["night"],
        "batch": record["batch"],
        "n_windows": scoped["n_windows"],
        "W": counts.get("W", 0),
        "N1": counts.get("N1", 0),
        "N2": counts.get("N2", 0),
        "N3": counts.get("N3", 0),
        "REM": counts.get("REM", 0),
        "n_M": scoped["excluded"].get("M", 0),
        "n_unscored": scoped["excluded"].get("?", 0) + sum(scoped["unknown"].values()),
        "hours_scored": f"{scoped['hours']:.2f}",
        "analysis_ratio": coverage,
        "status": status,
    }


def main():
    parser = argparse.ArgumentParser(description="核对 Sleep-EDF 睡眠分期标签")
    parser.add_argument("--data-root", nargs="+", default=["data/metadata"])
    parser.add_argument("--study", default="SC", choices=["SC", "ST"],
                        help="默认只核对 Sleep Cassette")
    parser.add_argument("--out", default="outputs/labels_check.csv")
    parser.add_argument("--metadata-only", action="store_true",
                        help="只有分期图、没有 PSG（此时不计算覆盖度）")
    parser.add_argument("--no-crop", action="store_true",
                        help="不裁剪首末清醒，统计整份分期图")
    args = parser.parse_args()

    records = find_records(args.data_root, study=args.study)
    records = [r for r in records if r["hypnogram"] is not None]
    if not records:
        print(f"在 {args.data_root} 下没找到任何 Hypnogram.edf。", file=sys.stderr)
        print("先跑 fetch_metadata.py，或按 README 第 2 节下载整包。", file=sys.stderr)
        return 1

    rows = []
    for index, record in enumerate(records, 1):
        record_hours = None
        if record["psg"] is not None and not args.metadata_only:
            import mne
            info = mne.io.read_raw_edf(record["psg"], preload=False, verbose="ERROR")
            record_hours = info.n_times / info.info["sfreq"] / 3600.0

        row = check_record(record, crop_wake=not args.no_crop, record_hours=record_hours)
        rows.append(row)
        print(f"[{index}/{len(records)}] {row['record']}  "
              f"{row['n_windows']:>4} 窗  "
              f"N1={row['N1']:<4} N3={row['N3']:<5} REM={row['REM']:<5} {row['status']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    totals = Counter()
    for row in rows:
        for name in CLASS_NAMES:
            totals[name] += row[name]
    grand = sum(totals.values())
    status_counts = Counter(row["status"] for row in rows)
    windows = [row["n_windows"] for row in rows]

    print("\n" + "=" * 62)
    print(f"记录数：{len(rows)}   被试数：{len({row['subject'] for row in rows})}")
    print(f"状态分布：{dict(status_counts)}")
    print(f"5 类窗数合计：{grand}")
    for name in CLASS_NAMES:
        share = totals[name] / grand * 100 if grand else 0
        print(f"  {name:<4} {totals[name]:>7}  {share:5.1f}%")
    print(f"剔除窗数：M={sum(r['n_M'] for r in rows)}  "
          f"未评分={sum(r['n_unscored'] for r in rows)}")
    print(f"每记录窗数：最少 {min(windows)}  中位 {int(np.median(windows))}  最多 {max(windows)}")
    if rows[0]["analysis_ratio"]:
        cov = [float(r["analysis_ratio"]) for r in rows if r["analysis_ratio"]]
        print(f"分析窗占记录比例：最低 {min(cov):.2f}  中位 {np.median(cov):.2f}")
    print(f"明细已写入：{out_path}")

    problems = [row for row in rows if row["status"] not in ("ok", "rare_n1")]
    if problems:
        print(f"\n[注意] {len(problems)} 条记录需要人工确认：")
        for row in problems[:15]:
            print(f"  {row['record']}: {row['status']}")
        if len(problems) > 15:
            print(f"  … 其余 {len(problems) - 15} 条见 CSV")
        return 2

    print("\n全部记录标签一致：8 种原始标记 → 5 类映射无越界。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
