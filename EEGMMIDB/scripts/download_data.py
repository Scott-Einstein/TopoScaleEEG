#!/usr/bin/env python
"""用 MNE 的 eegbci 下载器把 EEGMMIDB 拉到 data/ 下。

不需要手工下载 1.9 GB 压缩包再解压：mne.datasets.eegbci 会按需逐条
下载并校验，已存在的文件自动跳过，落盘路径形如
    data/MNE-eegbci-data/files/eegmmidb/1.0.0/S001/S001R04.edf

每个 run 约 2–3 MB。默认只下主任务 R04/R08/R12（每人约 8 MB），
要全量 109 人 × 14 run 用 --all-runs（约 3.4 GB）。

    python download_data.py --subjects 1 2 3      # 三人，主任务 run
    python download_data.py --subjects 1 --all-runs
    python download_data.py --all-subjects        # 109 人 × 主任务 run
    python download_data.py --all-subjects --all-runs   # 全量

与 OpenBMI / Sleep-EDF 的 fetch_metadata.py 不同：本数据集的标签内嵌在
EDF 注释通道里，没有"只下几 KB 元数据就能核对标签"的捷径，所以这里
下载的就是信号本身。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eegmmidb_io import (  # noqa: E402
    DATA_ROOT,
    MAIN_RUNS,
    N_SUBJECTS,
    RUNS,
    download_records,
    find_records,
)


def main():
    parser = argparse.ArgumentParser(description="用 MNE 下载 EEGMMIDB 到 data/")
    parser.add_argument("--subjects", type=int, nargs="*", default=None,
                        help="被试编号，如 --subjects 1 2 3（默认 1）")
    parser.add_argument("--all-subjects", action="store_true",
                        help=f"下载 S001–S{N_SUBJECTS:03d} 全部被试")
    parser.add_argument("--runs", type=int, nargs="*", default=list(MAIN_RUNS),
                        help="要下载的 run，默认 4 8 12（主任务）")
    parser.add_argument("--all-runs", action="store_true",
                        help="下载全部 14 个 run（含基线与执行 run）")
    parser.add_argument("--out", default=str(DATA_ROOT),
                        help="数据目录，默认本目录下的 data/")
    args = parser.parse_args()

    runs = list(RUNS) if args.all_runs else list(args.runs)
    bad_runs = [r for r in runs if not 1 <= r <= 14]
    if bad_runs:
        print(f"run 号越界：{bad_runs}（应为 1–14）", file=sys.stderr)
        return 1

    if args.all_subjects:
        subjects = list(range(1, N_SUBJECTS + 1))
    elif args.subjects:
        subjects = sorted(set(args.subjects))
    else:
        subjects = [1]

    bad = [s for s in subjects if not 1 <= s <= N_SUBJECTS]
    if bad:
        print(f"被试编号越界：{bad}（应为 1–{N_SUBJECTS}）", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"目标目录：{out_dir}")
    print(f"计划：{len(subjects)} 人 × {len(runs)} 个 run = {len(subjects) * len(runs)} 条记录\n")

    started = time.time()
    ok = 0
    failed = []
    for index, subject in enumerate(subjects, 1):
        try:
            files = download_records(subject, runs, path=out_dir)
            ok += len(files)
        except Exception as error:  # 单个被试失败不应中断整批
            failed.append(subject)
            print(f"  [S{subject:03d}] 失败：{str(error)[:80]}", file=sys.stderr)
            continue
        if index % 5 == 0 or index == len(subjects):
            elapsed = time.time() - started
            print(f"  [{index}/{len(subjects)}] 已就绪 {ok} 条  "
                  f"用时 {elapsed:.0f}s")

    info = find_records([out_dir])
    size = sum(r["path"].stat().st_size for r in info) / 1024 / 1024
    print(f"\n完成：{len(info)} 条记录，合计 {size:.1f} MB，"
          f"用时 {time.time() - started:.0f}s")
    if failed:
        print(f"失败被试：{failed}（可重跑同一命令补齐）", file=sys.stderr)

    print(f"\n下一步：python scripts/check_labels.py --data-root {out_dir}")
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
