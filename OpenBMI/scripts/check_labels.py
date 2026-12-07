#!/usr/bin/env python
"""核对 OpenBMI 左右手标签：逐 run 统计类别分布，并验证 value 编码是否一致。

输出 outputs/labels_check.csv，一行一个 run。
任何一处编码冲突都会在汇总里单独列出——这是后续所有结果的唯一凭据。
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openbmi_io import find_runs, read_events  # noqa: E402

# 实测 216 个 events.tsv 全部一致
EXPECTED = {"left_hand": 1, "right_hand": 2}

FIELDS = [
    "subject",
    "session",
    "acq",
    "run",
    "n_trials",
    "n_left",
    "n_right",
    "value_left",
    "value_right",
    "status",
]


def check_run(run):
    events = read_events(run["events"])
    labels = events["label"]
    values = events["value"]

    pairs = {}
    for label, value in zip(labels, values):
        if not (isinstance(value, float) and value != value):  # 跳过 NaN
            pairs.setdefault(label, set()).add(int(value))

    n_left = int((labels == "left_hand").sum())
    n_right = int((labels == "right_hand").sum())

    value_left = sorted(pairs.get("left_hand", []))
    value_right = sorted(pairs.get("right_hand", []))

    if n_left + n_right == 0:
        status = "empty"
    elif len(value_left) > 1 or len(value_right) > 1:
        status = "mapping_conflict"
    elif value_left and value_right:
        if value_left[0] != EXPECTED["left_hand"] or value_right[0] != EXPECTED["right_hand"]:
            status = "mapping_unexpected"
        elif n_left != n_right:
            status = "unbalanced"
        else:
            status = "ok"
    else:
        status = "no_value_column"

    return {
        "subject": run["subject"],
        "session": run["session"],
        "acq": run["acq"],
        "run": run["run"],
        "n_trials": n_left + n_right,
        "n_left": n_left,
        "n_right": n_right,
        "value_left": "|".join(str(v) for v in value_left) or "-",
        "value_right": "|".join(str(v) for v in value_right) or "-",
        "status": status,
    }


def main():
    parser = argparse.ArgumentParser(description="核对 OpenBMI 左右手标签")
    parser.add_argument("--data-root", default="data/nm000338")
    parser.add_argument("--out", default="outputs/labels_check.csv")
    parser.add_argument("--metadata-only", action="store_true",
                        help="数据目录只有元数据（由 fetch_metadata.py 生成）")
    args = parser.parse_args()

    try:
        runs = find_runs(args.data_root, metadata_only=args.metadata_only)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    if not runs:
        print(f"在 {args.data_root} 下没找到任何 run，请检查路径或下载是否完整。", file=sys.stderr)
        return 1

    rows = []
    for index, run in enumerate(runs, 1):
        print(f"[{index}/{len(runs)}] sub-{run['subject']} ses-{run['session']} "
              f"acq-{run['acq']} run-{run['run']}", end="  ")
        row = check_run(run)
        rows.append(row)
        print(f"{row['n_left']}L/{row['n_right']}R  {row['status']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    status_counts = Counter(row["status"] for row in rows)
    mapping = Counter((row["value_left"], row["value_right"]) for row in rows)
    trials = [row["n_trials"] for row in rows]

    print("\n" + "=" * 56)
    print(f"run 总数：{len(rows)}   状态分布：{dict(status_counts)}")
    print(f"标签编码 (left|right)：{dict(mapping)}")
    print(f"每 run trial 数：{sorted(set(trials))}   合计 {sum(trials)}")
    print(f"明细已写入：{out_path}")

    problems = [row for row in rows if row["status"] != "ok"]
    if problems:
        print(f"\n[注意] {len(problems)} 个 run 需要人工确认：")
        for row in problems[:20]:
            print(f"  sub-{row['subject']} ses-{row['session']} acq-{row['acq']}: {row['status']}")
        if len(problems) > 20:
            print(f"  … 其余 {len(problems) - 20} 条见 CSV")
        return 2

    print(f"\n全部 run 标签一致：left_hand={EXPECTED['left_hand']}、"
          f"right_hand={EXPECTED['right_hand']}，类别均衡。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
