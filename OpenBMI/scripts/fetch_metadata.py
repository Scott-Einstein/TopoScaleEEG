#!/usr/bin/env python
"""只抓元数据：不下载 62 GB 信号，也能完成标签核对与导联核对。

每个 run 只取三个小文件（events.tsv / channels.tsv / events.json），
全部 216 个 run 合计约 0.7 MB。抓完的目录可直接给 check_labels.py 用
（加 --metadata-only）。

用法：
    python scripts/fetch_metadata.py --out data/nm000338-meta
    python scripts/check_labels.py --data-root data/nm000338-meta --metadata-only
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://data.nemar.org/nm000338/v1.0.5"
SIDECARS = ("_events.tsv", "_channels.tsv", "_events.json")


def fetch(url, timeout=60, retries=4):
    """返回文件字节；404 返回 None；其他错误重试后仍失败则抛异常。"""
    last_error = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            last_error = error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
        if attempt < retries - 1:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{url} 下载失败：{last_error}")


def run_stem(subject, session, acq, run):
    return f"sub-{subject}_ses-{session}_task-imagery_acq-{acq}_run-{run}"


def main():
    parser = argparse.ArgumentParser(description="只下载 OpenBMI 元数据")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--out", default="data/nm000338-meta")
    parser.add_argument("--subjects", default="all", help="如 1,2,3 或 1-10，默认 all")
    parser.add_argument("--sessions", default="1,2")
    parser.add_argument("--acq", default="train,test")
    parser.add_argument("--train-run", type=int, default=1)
    parser.add_argument("--test-run", type=int, default=4)
    args = parser.parse_args()

    if args.subjects == "all":
        subjects = list(range(1, 55))
    else:
        subjects = []
        for chunk in args.subjects.split(","):
            if "-" in chunk:
                low, high = chunk.split("-")
                subjects.extend(range(int(low), int(high) + 1))
            else:
                subjects.append(int(chunk))
    sessions = [int(s) for s in args.sessions.split(",")]
    acqs = [a.strip() for a in args.acq.split(",")]
    run_map = {"train": args.train_run, "test": args.test_run}

    out_root = Path(args.out)
    total_bytes = 0
    fetched = skipped = missing = 0

    for subject in subjects:
        for session in sessions:
            for acq in acqs:
                stem = run_stem(subject, session, acq, run_map[acq])
                remote_dir = f"{args.base_url}/sub-{subject}/ses-{session}/eeg"
                local_dir = out_root / f"sub-{subject}" / f"ses-{session}" / "eeg"
                local_dir.mkdir(parents=True, exist_ok=True)

                got = 0
                for suffix in SIDECARS:
                    target = local_dir / f"{stem}{suffix}"
                    if target.exists() and target.stat().st_size > 0:
                        skipped += 1
                        got += 1
                        continue
                    try:
                        payload = fetch(f"{remote_dir}/{stem}{suffix}")
                    except RuntimeError as error:
                        print(f"[失败] {error}", file=sys.stderr)
                        continue
                    if payload is None:
                        continue
                    target.write_bytes(payload)
                    total_bytes += len(payload)
                    fetched += 1
                    got += 1

                if got == 0:
                    missing += 1
                    print(f"[缺失] sub-{subject} ses-{session} acq-{acq}（run-{run_map[acq]}）")

        print(f"sub-{subject} 完成（累计 {fetched} 个文件，{total_bytes / 1024:.0f} KB）", flush=True)

    print("\n" + "=" * 56)
    print(f"新下载：{fetched} 个文件，{total_bytes / 1024:.0f} KB")
    print(f"已存在跳过：{skipped} 个")
    if missing:
        print(f"[注意] {missing} 个 run 一个文件都没取到，检查 run 编号是否与 --train-run/--test-run 一致")
    print(f"元数据目录：{out_root}")
    print(f"下一步：python scripts/check_labels.py --data-root {out_root} --metadata-only")
    return 0 if missing == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
