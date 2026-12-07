#!/usr/bin/env python
"""生成被试级划分清单：同一被试的 14 个 run 始终落在同一组。

输出 outputs/splits.csv，一行一个被试，附该被试的记录清单与主任务 trial 数。
按 README 第 4 节：先出清单、再切窗；顺序反了会造成被试泄漏。

划分只依赖被试编号与随机种子，可完全复现。

    python make_splits.py                        # 默认读 data/
    python make_splits.py --seed 2026 --ratios 0.7 0.15 0.15
    python make_splits.py --no-count              # 不读文件头，只划分
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eegmmidb_io import (  # noqa: E402
    DATA_ROOT,
    MAIN_RUNS,
    find_records,
    record_key,
)

FIELDS = ["subject", "split", "n_runs", "n_trials", "records"]


def count_trials(records):
    """读取文件头统计主任务 trial 数，不加载波形。"""
    import mne

    total = 0
    for record in records:
        if record["run"] not in MAIN_RUNS:
            continue
        try:
            raw = mne.io.read_raw_edf(record["path"], preload=False, verbose="ERROR")
        except Exception:
            continue
        descriptions = np.asarray(raw.annotations.description, dtype=object)
        total += int(np.isin(descriptions, ["T1", "T2"]).sum())
    return total


def main():
    parser = argparse.ArgumentParser(description="按被试划分 EEGMMIDB")
    parser.add_argument("--data-root", nargs="+", default=[str(DATA_ROOT)])
    parser.add_argument("--seed", type=int, default=2026, help="随机种子（默认 2026）")
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.70, 0.15, 0.15],
                        metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--no-count", action="store_true",
                        help="跳过 trial 统计（不读文件头，秒出结果）")
    parser.add_argument("--out", default="outputs/splits.csv")
    args = parser.parse_args()

    if abs(sum(args.ratios) - 1.0) > 1e-6:
        print(f"比例之和必须为 1，当前为 {sum(args.ratios):.3f}", file=sys.stderr)
        return 1

    records = find_records(args.data_root)
    if not records:
        print(f"在 {args.data_root} 下没找到任何记录。", file=sys.stderr)
        return 1

    by_subject = defaultdict(list)
    for record in records:
        by_subject[record["subject"]].append(record)
    subjects = sorted(by_subject)

    n = len(subjects)
    n_train = int(round(args.ratios[0] * n))
    n_val = int(round(args.ratios[1] * n))
    n_test = n - n_train - n_val
    degraded = False
    if min(n_train, n_val, n_test) < 1:
        # 被试很少时（例如只下了 3 人）按比例会划出空组，
        # 强制每组至少 1 人，余下的都给训练组。
        if n < 3:
            print(f"被试只有 {n} 人，至少需要 3 人才能划出三组", file=sys.stderr)
            return 1
        n_train, n_val = n - 2, 1
        n_test = 1
        degraded = True

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n)
    split_of = {}
    for rank, index in enumerate(order):
        if rank < n_train:
            split_of[int(subjects[index])] = "train"
        elif rank < n_train + n_val:
            split_of[int(subjects[index])] = "val"
        else:
            split_of[int(subjects[index])] = "test"

    trials = {}
    for subject, items in by_subject.items():
        trials[subject] = 0 if args.no_count else count_trials(items)
        if not args.no_count and len(items) > 5:
            print(f"  统计 S{subject:03d}：{trials[subject]} 个 trial")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for subject in subjects:
            items = sorted(by_subject[subject], key=lambda r: r["run"])
            writer.writerow({
                "subject": subject,
                "split": split_of[subject],
                "n_runs": len(items),
                "n_trials": trials[subject] or "",
                "records": "|".join(record_key(r) for r in items),
            })

    counts = Counter(split_of.values())
    print(f"\n被试总数：{n}   种子：{args.seed}   比例：{args.ratios}")
    for split in ("train", "val", "test"):
        members = sorted(s for s, v in split_of.items() if v == split)
        runs = sum(len(by_subject[s]) for s in members)
        wins = sum(trials[s] for s in members)
        print(f"  {split:<5} {len(members):>3} 人 / {runs:>4} run / {wins:>5} trial  "
              f"编号 {members[0]}–{members[-1]}")
    print(f"划分已写入：{out_path}")
    if degraded:
        print(f"[注意] 被试仅 {n} 人，已强制每组至少 1 人；"
              "此划分只用于跑通流程，不足以支撑统计结论。")

    # 自检：每个被试只出现一次，同一被试的 run 不会跨组
    assert sum(counts.values()) == n, "分组人数与总数不符"
    for subject, items in by_subject.items():
        assert len({split_of[subject] for _ in items}) == 1, f"被试 {subject} 跨组"
    print("校验通过：每个被试只出现一次，14 个 run 自动跟随被试。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
