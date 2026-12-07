#!/usr/bin/env python
"""生成被试级划分清单：一个被试的所有 session 落在同一折。

输出 outputs/splits.csv（subject, fold），供后续基线与跨数据集验证直接读取。
划分只依赖被试编号与随机种子，可完全复现。
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openbmi_io import find_runs  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="按被试划分 OpenBMI 数据")
    parser.add_argument("--data-root", default="data/nm000338")
    parser.add_argument("--folds", type=int, default=5, help="折数（默认 5）")
    parser.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")
    parser.add_argument("--out", default="outputs/splits.csv")
    parser.add_argument("--metadata-only", action="store_true",
                        help="数据目录只有元数据（由 fetch_metadata.py 生成）")
    args = parser.parse_args()

    if args.folds < 2:
        print("折数至少为 2", file=sys.stderr)
        return 1

    try:
        runs = find_runs(args.data_root, metadata_only=args.metadata_only)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    if not runs:
        print(f"在 {args.data_root} 下没找到任何 run。", file=sys.stderr)
        return 1

    sessions = defaultdict(set)
    for run in runs:
        sessions[run["subject"]].add(run["session"])

    subjects = sorted(sessions)
    if len(subjects) < args.folds:
        print(f"被试只有 {len(subjects)} 人，少于折数 {args.folds}", file=sys.stderr)
        return 1

    incomplete = [s for s in subjects if len(sessions[s]) < 2]
    if incomplete:
        print(f"[注意] 以下被试 session 数不足 2：{incomplete}", file=sys.stderr)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(subjects)
    assignment = {int(subject): int(index % args.folds) for index, subject in enumerate(order)}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "fold"])
        for subject in subjects:
            writer.writerow([subject, assignment[subject]])

    fold_sizes = defaultdict(list)
    for subject, fold in assignment.items():
        fold_sizes[fold].append(subject)

    print(f"被试总数：{len(subjects)}   折数：{args.folds}   种子：{args.seed}")
    for fold in sorted(fold_sizes):
        members = sorted(fold_sizes[fold])
        print(f"  fold {fold}: {len(members)} 人  sub-{members[0]} … sub-{members[-1]}")
    print(f"划分已写入：{out_path}")

    assert len(assignment) == len(subjects), "有被试被重复分配"
    assert sum(len(v) for v in fold_sizes.values()) == len(subjects), "折内人数与总数不符"
    print("校验通过：每个被试只出现一次，session 自动跟随被试。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
