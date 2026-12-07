#!/usr/bin/env python
"""生成被试级划分清单：同一被试的两夜始终落在同一组。

输出 outputs/splits.csv，一行一个被试，附该被试的记录清单。
按 README 5.3：先出清单、再切窗；顺序反了会造成被试泄漏。

划分只依赖被试编号与随机种子，可完全复现。

    python make_splits.py --data-root data/metadata
    python make_splits.py --data-root data/metadata --seed 2026 --ratios 0.7 0.15 0.15
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sleep_edf_io import CROP_WAKE_SEC, find_records, record_key  # noqa: E402

FIELDS = ["subject", "split", "n_nights", "records", "n_windows"]


def main():
    parser = argparse.ArgumentParser(description="按被试划分 Sleep-EDF")
    parser.add_argument("--data-root", nargs="+", default=["data/metadata"])
    parser.add_argument("--study", default="SC", choices=["SC", "ST"])
    parser.add_argument("--seed", type=int, default=2026, help="随机种子（默认 2026）")
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.70, 0.15, 0.15],
                        metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--out", default="outputs/splits.csv")
    args = parser.parse_args()

    if abs(sum(args.ratios) - 1.0) > 1e-6:
        print(f"比例之和必须为 1，当前为 {sum(args.ratios):.3f}", file=sys.stderr)
        return 1

    records = find_records(args.data_root, study=args.study)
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
    if min(n_train, n_val, n_test) < 1:
        print(f"被试只有 {n} 人，无法按 {args.ratios} 划分", file=sys.stderr)
        return 1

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

    # 窗数只作参考；没有分期图时留空。按裁剪后的口径统计，
    # 与 check_labels / 切窗保持一致（否则会把整段尾部清醒算进去）。
    windows = {}
    for subject, items in by_subject.items():
        total = 0
        for record in items:
            if record["hypnogram"] is None:
                continue
            from sleep_edf_io import stage_counts
            total += stage_counts(record, wake_sec=CROP_WAKE_SEC)["n_windows"]
        windows[subject] = total

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for subject in subjects:
            items = sorted(by_subject[subject], key=lambda r: r["night"])
            writer.writerow({
                "subject": subject,
                "split": split_of[subject],
                "n_nights": len(items),
                "records": "|".join(record_key(r) for r in items),
                "n_windows": windows[subject] or "",
            })

    counts = Counter(split_of.values())
    print(f"被试总数：{n}   种子：{args.seed}   比例：{args.ratios}")
    for split in ("train", "val", "test"):
        members = sorted(s for s, v in split_of.items() if v == split)
        nights = sum(len(by_subject[s]) for s in members)
        wins = sum(windows[s] for s in members)
        print(f"  {split:<5} {len(members):>3} 人 / {nights:>3} 夜 / {wins:>6} 窗  "
              f"编号 {members[0]}–{members[-1]}")
    print(f"划分已写入：{out_path}")

    # 自检：每个被试只出现一次，同一被试的两夜不会跨组
    assert sum(counts.values()) == n, "分组人数与总数不符"
    for subject, items in by_subject.items():
        assert len({split_of[subject] for _ in items}) == 1, f"被试 {subject} 跨组"
    print("校验通过：每个被试只出现一次，两夜自动跟随被试。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
