#!/usr/bin/env python
"""EEGMMIDB（PhysioNet eegmmidb v1.0.0）最小读取器。

只做四件事：定位记录、按需下载、读 EDF、按 [1, 3) 秒切段。
不做滤波、不做重参考、不做跨库导联对齐——那些属于后续分工。

数据由 MNE 内置的 eegbci 下载器拉到 <本目录>/data/ 下，落盘路径形如
    data/MNE-eegbci-data/files/eegmmidb/1.0.0/S001/S001R04.edf
不需要手工解压整包，也不需要事先准备本地数据。

T1/T2 的语义随 run 变，这是本数据集唯一的坑：
    单侧握拳 run（R03/04/07/08/11/12）：T1 = 左手，T2 = 右手
    双侧手足 run（R05/06/09/10/13/14）：T1 = 双手，T2 = 双脚
所以任何映射都必须先读 run 号，本模块用 run_kind() 强制这一点，
不做"全局 T1=左手"的假设。

采样率不统一：S088 / S092 / S100 为 128 Hz，其余 106 人为 160 Hz，
故 load_raw 默认统一重采样到 100 Hz，不要假设原始就是 160 Hz。

用法：
    python eegmmidb_io.py --epoch                       # 试切已下载的记录
    python eegmmidb_io.py --download 1 2 --runs 4 8 12 # 先下载再自检
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# 数据目录固定在本文件同级的 data/ 下，不依赖当前工作目录
DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

N_SUBJECTS = 109
RUNS = tuple(range(1, 15))
MAIN_RUNS = (4, 8, 12)            # 左右手运动想象，主任务

BASELINE_RUNS = (1, 2)
UNILATERAL_RUNS = (3, 4, 7, 8, 11, 12)
BILATERAL_RUNS = (5, 6, 9, 10, 13, 14)

# run -> 范式类型；决定 T1/T2 该怎么读
RUN_KIND = {
    1: "baseline", 2: "baseline",
    **{run: "unilateral" for run in UNILATERAL_RUNS},
    **{run: "bilateral" for run in BILATERAL_RUNS},
}
# run -> 执行还是想象
RUN_TASK = {
    1: "rest", 2: "rest",
    3: "execution", 4: "imagery", 5: "execution", 6: "imagery",
    7: "execution", 8: "imagery", 9: "execution", 10: "imagery",
    11: "execution", 12: "imagery", 13: "execution", 14: "imagery",
}
# 位置编码（EDF 注释里的 T1/T2）在每类 run 中代表什么，与标签值无关
POSITION_LABEL = {
    "unilateral": {1: "left_hand", 2: "right_hand"},
    "bilateral": {1: "both_fists", 2: "both_feet"},
}
# 主任务的类别顺序：编号 1、2 与 EDF 的位置编码一致
CLASS_NAMES = ("left_hand", "right_hand")
EVENT_ID = {"T1": 1, "T2": 2}

SFREQ_TARGET = 100.0     # README 第 4 节统一口径
WINDOW_SEC = (1.0, 3.0)  # 提示后 [1, 3) 秒

_RECORD_RE = re.compile(r"^S(\d{3})R(\d{2})\.edf$", re.IGNORECASE)


def download_records(subjects, runs, path=None, verbose=False):
    """用 MNE 的 eegbci 下载器把指定记录拉到 data/ 下，返回本地路径。

    已存在的文件会被跳过，重复调用是安全的。update_path=False 避免
    修改用户的 mne-python 全局配置。
    """
    from mne.datasets import eegbci

    target = Path(path) if path else DATA_ROOT
    target.mkdir(parents=True, exist_ok=True)

    if isinstance(subjects, int):
        subjects = [subjects]
    if isinstance(runs, int):
        runs = [runs]

    files = []
    for subject in subjects:
        found = eegbci.load_data(
            subject, list(runs), path=str(target),
            update_path=False, verbose="INFO" if verbose else "ERROR",
        )
        files.extend(Path(item) for item in found)
    return files


def find_records(roots=None, subjects=None, runs=None):
    """扫描若干目录，收集全部 SxxxRyy.edf，按 (被试, run) 去重。

    roots 默认只查 data/；MNE 下载器的多级目录由 rglob 自动覆盖。
    subjects / runs 给定时只保留对应记录，便于只跑几名被试。
    """
    if roots is None:
        roots = [DATA_ROOT]
    if isinstance(roots, (str, Path)):
        roots = [roots]

    found = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.edf")):
            match = _RECORD_RE.match(path.name)
            if match is None:
                continue
            subject, run = int(match.group(1)), int(match.group(2))
            if subjects and subject not in subjects:
                continue
            if runs and run not in runs:
                continue
            key = (subject, run)
            if key in found:
                continue
            found[key] = {
                "subject": subject,
                "run": run,
                "path": path,
                "kind": RUN_KIND.get(run, "unknown"),
                "task": RUN_TASK.get(run, "unknown"),
            }

    return sorted(found.values(), key=lambda r: (r["subject"], r["run"]))


def record_key(record):
    """记录标识，如 S001R04。"""
    return f"S{record['subject']:03d}R{record['run']:02d}"


def run_kind(run):
    """该 run 的范式类型：baseline / unilateral / bilateral。"""
    if run not in RUN_KIND:
        raise ValueError(f"run 号越界：{run}，应为 1–14")
    return RUN_KIND[run]


def run_labels(run):
    """该 run 的位置编码 -> 语义。基线 run 返回空字典。

    返回的是 {1: "left_hand", 2: "right_hand"} 这类映射，**不是**标签值；
    下游要的是 0/1 还是 1/2 由训练脚本决定。
    """
    kind = run_kind(run)
    return dict(POSITION_LABEL.get(kind, {}))


def standardize_names(raw):
    """把 EDF 里的 'Fc5.' / 'C3..' 统一成 'FC5' / 'C3'。

    EEGMMIDB 的通道名带尾点、大小写混排，与 channels.csv 和 MNE 的
    标准 10-05 名称都不一致；不统一的话，任何按名字取导联的代码都会
    静默取不到通道。这里直接复用 MNE 官方的 eegbci.standardize，
    保证与本仓库 channels.csv 的 64 个名字完全对齐。
    """
    try:
        from mne.datasets import eegbci

        eegbci.standardize(raw)
    except Exception:  # 极端情况下退回最简规则
        raw.rename_channels({name: name.strip(".") for name in raw.ch_names})
    return raw


def load_raw(record, preload=False, resample=SFREQ_TARGET, to_uv=True):
    """读取一条记录，可选重采样与单位换算。

    原始单位是 V，to_uv 时乘 1e6；原始采样率 160 Hz，但有三人是 128 Hz，
    所以这里按目标频率重采样而不是假设 160。
    不做重参考：README 第 4 节要求保留原始参考。
    """
    import mne

    raw = mne.io.read_raw_edf(record["path"], preload=preload, verbose="ERROR")

    if resample and abs(float(raw.info["sfreq"]) - resample) > 0.1:
        raw.resample(resample, verbose="ERROR")
    if to_uv:
        raw.apply_function(lambda x: x * 1e6, verbose=False)
    return standardize_names(raw)


def events_of(raw, record):
    """取该记录的事件，位置编码固定为 T1=1、T2=2。

    基线 run 没有 T1/T2，直接报错而不是返回空数组——
    静默返回空会让上游在几百条记录里排查很久。
    """
    import mne

    if record["kind"] == "baseline":
        raise ValueError(f"{record_key(record)} 是基线 run，没有 T1/T2 事件")

    events, _ = mne.events_from_annotations(
        raw, event_id=EVENT_ID, verbose="ERROR",
    )
    if len(events) == 0:
        raise ValueError(f"{record_key(record)} 没有解析到 T1/T2 事件")
    return events


def epoch_record(record, window=WINDOW_SEC, resample=SFREQ_TARGET, filter_band=None):
    """按提示后 [1, 3) 秒切段，返回 X（µV）、y 与元信息。

    X 形状 (n_trials, n_channels, n_times)，y 为 1/2（位置编码）。
    filter_band 给定时先做带通；主任务常用 (8, 30)，预训练不要传——
    谱损失需要宽带信号。
    """
    import mne

    raw = load_raw(record, preload=True, resample=resample, to_uv=True)
    if filter_band:
        raw.filter(*filter_band, fir_design="firwin",
                   skip_by_annotation="edge", verbose="ERROR")

    events = events_of(raw, record)
    epochs = mne.Epochs(
        raw, events, event_id=EVENT_ID,
        tmin=window[0], tmax=window[1],
        baseline=None, preload=True, verbose="ERROR",
    )
    if len(epochs) == 0:
        raise ValueError(f"{record_key(record)} 在 {window} 秒内切不出任何段")

    return {
        "X": epochs.get_data(copy=True),
        "y": epochs.events[:, -1].astype(int),
        "ch_names": list(epochs.ch_names),
        "sfreq": float(epochs.info["sfreq"]),
        "times": epochs.times,
    }


def dataset_summary(roots=None, subjects=None):
    """统计已下载记录数、被试数、缺失组合与采样率分布，用于快速自检。"""
    records = find_records(roots, subjects=subjects)
    subjects_found = sorted({r["subject"] for r in records})
    have = {(r["subject"], r["run"]) for r in records}
    missing = [
        (s, run) for s in range(1, N_SUBJECTS + 1) for run in RUNS
        if (s, run) not in have
    ]
    per_subject = Counter(r["subject"] for r in records)
    return {
        "records": records,
        "n_records": len(records),
        "subjects": subjects_found,
        "n_subjects": len(subjects_found),
        "missing": missing,
        "incomplete_subjects": sorted(s for s, n in per_subject.items() if n < 14),
        "n_main": sum(1 for r in records if r["run"] in MAIN_RUNS),
    }


def main():
    parser = argparse.ArgumentParser(description="EEGMMIDB 读取器自检")
    parser.add_argument("--data-root", nargs="+", default=[str(DATA_ROOT)],
                        help="数据目录，默认本目录下的 data/")
    parser.add_argument("--download", type=int, nargs="*", default=None,
                        metavar="SUBJECT", help="先下载这些被试，如 --download 1 2")
    parser.add_argument("--runs", type=int, nargs="*", default=list(MAIN_RUNS),
                        help="配合 --download 使用，默认 4 8 12")
    parser.add_argument("--epoch", action="store_true",
                        help="试切一条记录，打印张量形状与类别计数")
    args = parser.parse_args()

    if args.download:
        files = download_records(args.download, args.runs, path=args.data_root[0])
        print(f"已下载 {len(files)} 条记录到 {args.data_root[0]}")

    info = dataset_summary(args.data_root)
    if info["n_records"] == 0:
        print(f"在 {args.data_root} 下没找到任何 SxxxRyy.edf。", file=sys.stderr)
        print("先跑：python scripts/download_data.py --subjects 1", file=sys.stderr)
        return 1

    print(f"记录数：{info['n_records']}  （其中主任务 R04/08/12：{info['n_main']}）")
    print(f"被试数：{info['n_subjects']}  编号 "
          f"{info['subjects'][0]}–{info['subjects'][-1]}")
    if info["missing"]:
        print(f"尚未下载：{len(info['missing'])} 个组合，例如 "
              f"{[f'S{s:03d}R{r:02d}' for s, r in info['missing'][:5]]}")
    else:
        print("尚未下载：无（109 × 14 全部就位）")

    if args.epoch:
        target = next((r for r in info["records"] if r["run"] in MAIN_RUNS), None)
        if target is None:
            print("\n[提示] 当前没有主任务 run，跳过切窗自检。", file=sys.stderr)
            return 0
        batch = epoch_record(target)
        counts = np.bincount(batch["y"], minlength=3)[1:]
        print(f"\n示例 {record_key(target)}（{run_kind(target['run'])}）："
              f"X={batch['X'].shape}，y 计数={dict(zip(CLASS_NAMES, counts))}，"
              f"fs={batch['sfreq']:.0f} Hz")
        print(f"位置编码含义：{run_labels(target['run'])}")
        print(f"数值范围：{batch['X'].min():.1f} ~ {batch['X'].max():.1f} µV")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
