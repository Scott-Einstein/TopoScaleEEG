#!/usr/bin/env python
"""只下载 Hypnogram.edf（分期图），约 0.7 MB，不碰 8 GB 的 PSG。

用途：没下整包时也能完成标签核对与被试划分——分期图只有几 KB，
153 份合计不到 1 MB，却包含全部分期标签与每个 30 s 窗的时间戳。

    python fetch_metadata.py                          # SC，写入 data/metadata/
    python fetch_metadata.py --study ST               # 遥测子研究
    python fetch_metadata.py --out D:/SleepEDF/meta
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://physionet.org/files/sleep-edfx/1.0.0"
FOLDERS = {"SC": "sleep-cassette", "ST": "sleep-telemetry"}
_EDF_RE = re.compile(r"([A-Z0-9]+-Hypnogram\.edf)")


def list_hypnograms(url, retries=4):
    """从目录索引页解析出全部 Hypnogram 文件名（去重、排序）。"""
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                html = response.read().decode("utf-8", errors="replace")
            names = sorted(set(_EDF_RE.findall(html)))
            if names:
                return names
            last_error = RuntimeError("索引页里没有找到 Hypnogram 文件")
        except (urllib.error.URLError, TimeoutError) as error:
            last_error = error
        if attempt < retries:
            time.sleep(2 * attempt)
    raise RuntimeError(f"读取索引失败：{url}（{last_error}）")


def download(url, dest, retries=4):
    """下载单个文件；已存在且非空则跳过。返回是否真的下载了。"""
    if dest.exists() and dest.stat().st_size > 0:
        return False
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return True
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == retries:
                raise RuntimeError(f"下载失败：{url}（{error}）")
            time.sleep(2 * attempt)
    return False


def main():
    parser = argparse.ArgumentParser(description="下载 Sleep-EDF 分期图（免下整包）")
    parser.add_argument("--study", default="SC", choices=["SC", "ST"],
                        help="SC = Sleep Cassette（默认），ST = Sleep Telemetry")
    parser.add_argument("--out", default="data/metadata",
                        help="输出目录，默认 data/metadata")
    args = parser.parse_args()

    folder = FOLDERS[args.study]
    index_url = f"{BASE}/{folder}/"
    out_dir = Path(args.out) / folder
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"读取索引：{index_url}")
    try:
        names = list_hypnograms(index_url)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"共 {len(names)} 个分期图，输出到 {out_dir}")

    total = 0
    fetched = 0
    for index, name in enumerate(names, 1):
        dest = out_dir / name
        try:
            if download(f"{index_url}{name}", dest):
                fetched += 1
            total += dest.stat().st_size
        except RuntimeError as error:
            print(f"  [{index}] {error}", file=sys.stderr)
            continue
        if index % 25 == 0 or index == len(names):
            print(f"  [{index}/{len(names)}] 已就绪 {index} 个")

    print(f"\n完成：{len(names)} 个分期图，本次新下载 {fetched} 个，"
          f"合计 {total / 1024:.0f} KB")
    print(f"下一步：python check_labels.py --data-root {args.out} --metadata-only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
