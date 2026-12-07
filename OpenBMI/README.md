# OpenBMI 数据集简介

## 数据集是什么

OpenBMI 数据集（NEMAR 编号 `nm000338`，对应 Lee et al. 2019）是一套面向脑机接口（BCI）研究的多范式 EEG 公开数据集，由韩国高丽大学 Seong-Whan Lee 团队发布，并配套开源工具箱 OpenBMI。原始研究覆盖**运动想象（MI）、事件相关电位（ERP / P300 拼写器）和稳态视觉诱发电位（SSVEP）**三大范式，核心目的是量化"BCI 文盲率"（BCI illiteracy）以及解码性能在**跨被试、跨 session** 上的波动。NEMAR 上的 `nm000338` 是其中的 **MI 子集**。

> 详情请了解[原网页](https://nemar.org/dataset/nm000338?v=v1.0.5)

## 如何获取

数据集总量约 **121.2 GB**，超过 NEMAR 网页一键打包的 100 GB 上限，因此需要通过命令行下载：

- **NEMAR CLI（推荐）**：`nemar dataset download nm000338`，支持断点续传
- **只下载部分被试**：`nemar dataset download nm000338 --subjects sub-01,02`，同样支持 `--sessions` / `--tasks` 过滤
- **DataLad / git-annex**：`datalad clone https://github.com/nemarDatasets/nm000338` 后进入目录执行 `datalad get .`
- **wget / curl**：按清单文件生成下载链接列表后 `wget -xc -i urls.txt` 批量下载

默认跳过 `stimuli/` 与 `derivatives/` 目录，需要时追加 `--stimuli --derivatives`。工具箱代码需从 GitHub 单独获取。

> 详情请了解[原网页](https://github.com/PatternRecognition/OpenBMI)

### 体积构成

| 部分 | 大小 | 说明 |
| --- | --- | --- |
| BIDS 主体（`sub-*/`） | 约 **62 GB** | 54 人 × 2 session × 2 run × 270–300 MB，分析只需这部分 |
| `sourcedata/` | 约 59 GB | 原始 `.mat` 副本，一般不必下载 |
| `code/`、`.nemar/` | 很小 | 转换脚本与元数据 |

### 依赖工具安装

- **nemar-cli**：参考官方安装指南 <https://docs.nemar.org/cli/getting-started/installation/>
- **GitHub CLI**（可选）：`winget install GitHub.cli`
- **nemar-py**（nemar-cli 不可用时的替代方案）：

  ```bash
  pip install nemar-py[datalad]
  nemar-py download nm000338
  # 或指定输出目录
  nemar-py download nm000338 -o D:\NEMAR_Datasets\nm000338
  ```

  注意：需将 nemar-py 加入环境变量后再调用。

## 主要内容

- **被试**：54 名健康被试（编号 `sub-1` … `sub-54`，连续无缺号；24–35 岁，男 29 / 女 25），每人间隔数日完成 **2 个 session**
- **采集**：62 导 EEG + 4 导 EMG，BrainAmp 放大器，**1000 Hz** 采样，鼻尖参考、AFz 接地，阻抗 < 10 kΩ，工频 60 Hz
- **规模**：每个 run 100 个 trial（左右手各 50），每 session 含 train/test 两个 run 共 **200 个 trial**，每人 2 个 session 共 **400 个 trial**；全库 216 个 run、**21,600 个 trial**（已逐文件实测）
- **单 trial 时序**：注视十字 3 s → 箭头提示后执行 **4 s 抓握想象** → 空屏 6 ± 1.5 s
- **附加数据**：静息态 EEG、伪迹记录（眨眼 / 眼动 / 咬牙 / 手臂发力）以及心理生理状态问卷
- **EMG 的用途**：EMG1–4 记录双臂肌电，用于判断被试是否真的发力（质控线索），**不是分类特征**
- **基准结果**：MI 平均解码准确率 71.1% ± 0.15，BCI 文盲率 53.7%（ERP、SSVEP 分别为 96.7% / 95.1% 与 11.1% / 10.2%）

## 目录与文件命名

NEMAR 版本已整理为 **BIDS** 结构，信号文件为 **BDF**（BioSemi 32-bit），每个 run 约 270–300 MB：

```
nm000338/
├── participants.tsv                     # 被试人口学
├── sub-1/
│   ├── ses-1/
│   │   └── eeg/
│   │       ├── sub-1_ses-1_task-imagery_acq-train_run-1_eeg.bdf        # 离线校准
│   │       ├── sub-1_ses-1_task-imagery_acq-train_run-1_events.tsv     # 事件与标签
│   │       ├── sub-1_ses-1_task-imagery_acq-train_run-1_events.json    # 标签字典
│   │       ├── sub-1_ses-1_task-imagery_acq-train_run-1_channels.tsv   # 导联名（权威）
│   │       ├── sub-1_ses-1_task-imagery_acq-test_run-4_eeg.bdf         # 在线测试
│   │       └── sub-1_ses-1_space-CapTrak_electrodes.tsv                # 电极坐标
│   └── ses-2/ …                         # 结构与 ses-1 相同
└── sub-2/ …
```

三个要点：

1. **用 `acq-` 区分阶段，不要依赖 `run-` 编号**。`acq-train` 是离线校准记录，`acq-test` 是带反馈的在线测试记录；`run-1` / `run-4` 只是当前版本的编号，换被试可能变化。
2. **导联名以 `_channels.tsv` 为准**，电极坐标在 `space-CapTrak_electrodes.tsv`（62 导 + 4 导 EMG）。BDF 读出的通道名可能带尾点或与标准名不符，必须按位置对齐后再使用，不要硬编码通道顺序。
3. `_events.json` 里存着标签字典（`Levels`），是核对标签编码的最终依据。

## 标签含义

- 二分类运动想象：`left_hand`（左手抓握想象）与 `right_hand`（右手抓握想象）
- 标签写在 `sub-*/ses-*/eeg/*_events.tsv` 的 `trial_type` 列，同时 `value` 列存数字编码：**`left_hand` = 1、`right_hand` = 2**
- 该编码已用全部 **216 个 run** 逐文件核对，结果一致（见 `outputs/labels_check.csv`）。注意 NEMAR 页面的自动摘要把两者写反了，**以事件表为准**
- 事件为视觉箭头提示（视觉模态、同步呈现），trial 区间标注为 [0, 4] s

## 使用方法

工具箱 v3.0 按模块组织：

- `Examples`：`run_MI` / `run_ERP` / `run_SSVEP` 入门脚本
- `BMI_modules`：预处理、特征提取、交叉验证、LDA 训练、数据加载、在线 / TCP-IP、可视化
- `GUI module`：OpenMI2、OpenSSVEP、new_p300
- `Paradigm`：基于 Psychtoolbox 的刺激呈现
- `GigaScience`：论文复现代码

本项目的数据用法：

- 只取 `acq-train`（离线校准）记录，窗口为提示后 **[1, 3) s**，即与运动想象期重叠的 2 秒
- **同一被试的两个 session 必须留在同一组**，划分以被试为单位，不能按 session 拆
- 典型流程：读取 BDF → 按 `channels.tsv` 校正导联名 → 取 EEG 导联 → 按 `events.tsv` 切窗 → CSP / FBCSP / 对数方差特征 → LDA 分类 → 被试内或跨 session 交叉验证

若只想做算法基准对比，也可用 MOABB 的 `Lee2019_MI` 直接读取。

> 详情请了解[原网页](https://github.com/PatternRecognition/OpenBMI)

## 不下载信号也能做的核对

`events.tsv` / `channels.tsv` / `events.json` 都是几 KB 的文本，可直接从 NEMAR 按 URL 抓取，**全部 216 个 run 合计约 1.5 MB**，足以完成标签核对、导联核对与被试划分，无需下载 62 GB 的 BDF。只有质控（波形、坏导、工频）必须碰信号，届时抽 1–2 个 run（每个约 300 MB）即可。

```bash
python scripts/fetch_metadata.py --out data/nm000338-meta        # 约 1.5 MB
python scripts/check_labels.py --data-root data/nm000338-meta --metadata-only
python scripts/make_splits.py --data-root data/nm000338-meta --metadata-only
```

## 本地脚本

`scripts/` 下五个脚本，依赖 `mne` 与 `matplotlib`（`pip install mne matplotlib`）。数据默认放 `OpenBMI/data/nm000338/`，可用 `--data-root` 指定。

```bash
# 0. 只抓元数据（免下载，约 1.5 MB）
python scripts/fetch_metadata.py --out data/nm000338-meta

# 1. 核对左右手标签：逐 run 统计类别分布，输出 outputs/labels_check.csv
python scripts/check_labels.py --data-root data/nm000338-meta --metadata-only

# 2. 生成被试划分清单（session 跟随被试）：输出 outputs/splits.csv
python scripts/make_splits.py --data-root data/nm000338-meta --metadata-only --folds 5 --seed 0

# 3. 质控：坏导 / 平直道 / 60 Hz 工频（需先下载 BDF），输出 qc_metrics.csv 与 qc_report.md
python scripts/qc_report.py --data-root data/nm000338 --max-subjects 3

# 4. 读取器（被上面脚本复用，也可单独调用）
python scripts/openbmi_io.py --data-root data/nm000338 --epoch
```

## 许可与引用

数据与代码遵循 **GPL-3.0**，再分发和衍生使用需遵守其条款（以 NEMAR 页面标注为准）。

论文：Lee et al., *GigaScience* 2019, doi:10.1093/gigascience/giz002；数据版本 DOI：10.82901/nemar.nm000338。

引用格式（英文原文）：

> Min-Ho Lee, O-Yeon Kwon, Yong-Jeong Kim, Hong-Kyung Kim, Young-Eun Lee, John Williamson, Siamac Fazli, Seong-Whan Lee (2026) Lee et al. 2019 (Motor Imagery) — EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy (v1.0.5). NEMAR. https://doi.org/10.82901/nemar.nm000338

> 详情请了解[原网页](https://nemar.org/dataset/nm000338?v=v1.0.5)
