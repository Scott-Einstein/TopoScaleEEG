# Sleep-EDF Expanded 数据集简介与使用说明

**版本** v1.0.0 ｜ **发布** 2013-10-24（2018-07 扩至 197 份记录）｜ **贡献者** Bob Kemp ｜ **许可** Open Data Commons Attribution 1.0


## 1. 数据集是什么、用来做什么

Sleep-EDF Expanded 是 PhysioNet 上的公开**整夜多导睡眠图（PSG）**数据库：197 份整夜记录，同步采集 EEG、水平 EOG、颏下 EMG 与事件标记，部分记录另有口鼻呼吸和直肠体温；每份记录配一份由技师**逐 30 秒窗人工判读**的睡眠分期图（hypnogram）。

| 属性 | 值 |
|---|---|
| 记录数 | 197 份（Sleep Cassette 153 + Sleep Telemetry 44） |
| 通道 | 2 路双极 EEG + 水平 EOG + 颏下 EMG（部分含呼吸、体温） |
| 采样率 | EEG / EOG 100 Hz；SC 的 EMG 包络与事件标记 1 Hz |
| 判读规范 | 1968 年 Rechtschaffen & Kales（R&K）手册，30 秒一窗 |
| 格式 | PSG 为 EDF，hypnogram 为 EDF+ |
| 标签 | W、1、2、3、4、R、M、? 共 8 种 |

**两类用途。** 原始目的是睡眠生理研究：SC 研究年龄对健康人睡眠结构的影响（1987–1991），ST 研究替马西泮（temazepam）对入睡困难者的影响（1994）。今天它更主要作为**自动睡眠分期的公开基准**——两路低密度双极 EEG、单夜连续长时程，正好用来检验"少导联、跨被试"条件下的表征迁移能力，这也是本项目拿它做跨任务适配队列的原因。

**两条与研究设计直接相关的性质**，读数据前必须知道：

1. **判读依据不是 AASM 的中央区导联。** 分期按 R&K 手册做，但用的是 **Fpz-Cz / Pz-Oz** 而非 C4-A1 / C3-A2。因此"标签来自中央区 30 秒窗"这一常见假设在这里不成立，慢波与纺锤波的形态也与教科书图例不完全一致。
2. **采集不在实验室。** SC 是居家、Walkman 大小的盒式记录仪，电极阻抗与体位不受控；伪迹、坏段、导联脱落是常态而非例外。

> 详情请了解[原网页](https://physionet.org/content/sleep-edfx/1.0.0/)


## 2. 如何获取

四种方式按需选一种。**v1.0.0 开放获取，无需申请权限或签署 DUA。**

**A. 网页点击下载（最省事）**

直接访问[数据集原网页](https://physionet.org/content/sleep-edfx/1.0.0/)，翻到页面最底部的 **Files** 部分，点击压缩包即可下载（共约 **8.1 GB**）。适合不熟悉命令行的场景，也方便先确认页面上的版本与许可信息。

**B. 整包下载（命令行，推荐脚本化）**

```bash
curl -L -C - -o sleep-edfx-1.0.0.zip \
  https://physionet.org/content/sleep-edfx/get-zip/1.0.0/
unzip sleep-edfx-1.0.0.zip
```

压缩包 **8,715,317,980 字节（约 8.1 GiB）**，解压后体积几乎不变（EDF 压缩率很低）。`-C -` 支持断点续传。

**C. 按文件下载**（只做 SC 可省约 0.8 GB）

```bash
BASE=https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette
curl -O $BASE/SC4001E0-PSG.edf -O $BASE/SC4001EC-Hypnogram.edf
```

**D. MNE 按需拉取**（自动下载并缓存到 `~/mne_data`）

```python
from mne.datasets.sleep_physionet import age, temazepam
sc = age.fetch_data(subjects=[0, 1], recording=[1, 2])   # SC，返回 [(psg, hyp), ...]
st = temazepam.fetch_data(subjects=[0, 1])               # ST
```

解压后的目录结构：

```
sleep-edfx-1.0.0/
├── RECORDS  SHA256SUMS.txt
├── SC-subjects.xls  ST-subjects.xls     # 被试年龄 / 性别 / 记录起止时间
├── sleep-cassette/   SC4001E0-PSG.edf + SC4001EC-Hypnogram.edf …  （306 个文件）
└── sleep-telemetry/  ST7011J0-PSG.edf + ST7011JP-Hypnogram.edf …  （88 个文件）
```

**两点提醒**：数据是 394 个几十 MB 的文件，放本地磁盘，不要放 OneDrive 等同步目录；下载完先用 `SHA256SUMS.txt` 校验，比逐个打开检查省事。

> 详情请了解[原网页](https://physionet.org/content/sleep-edfx/1.0.0/)


## 3. 主要数据内容

### 3.1 两个子研究

两个子研究共享同一套通道与判读规范，差异在人群、场景与记录时长。

| 项目 | Sleep Cassette（SC） | Sleep Telemetry（ST） |
|---|---|---|
| 记录数 | **153**（78 人 × 2 夜 − 3 夜缺失） | **44**（22 人 × 2 夜） |
| 人群 | 25–101 岁健康白人，无睡眠相关用药 | 轻度入睡困难，其余健康 |
| 场景 | 居家，便携盒式记录仪 | 医院，微型遥测系统 |
| 时长 | 每夜约 **20 小时**（含傍晚与清晨清醒） | 每夜约 **9 小时** |
| 设计 | 连续两昼夜 | 两夜，一晚服药一晚安慰剂 |
| 采样 | EEG / EOG 100 Hz，EMG 包络 1 Hz | EEG / EOG / EMG 均 100 Hz |
| 附加通道 | 常有口鼻呼吸、直肠体温（1 Hz） | 无 |

**本项目主分析只用 SC 的 153 份。** ST 只有 44 份，且服药 / 安慰剂设计会系统性改变睡眠结构，样本量不足以支撑独立评估，留作可选的外部验证集。

**已逐文件核对**（对照 PhysioNet 目录清单）：SC 共 153 份 PSG，被试编号 `00–82`，其中 `39 / 68 / 69 / 78 / 79` 无任何数据，故实际 78 人；`13` 缺第 2 夜，`36`、`52` 缺第 1 夜。ST 共 44 份，被试编号 `01–24`，22 人两夜齐全。**不要按 `range(83)` 硬编码遍历**，缺失编号会直接抛异常。

### 3.2 通道

| 通道名（EDF 内原名） | 类型 | 采样率 | 说明 |
|---|---|---|---|
| `EEG Fpz-Cz` | EEG | 100 Hz | 额–中央双极导联 |
| `EEG Pz-Oz` | EEG | 100 Hz | 顶–枕双极导联 |
| `EOG horizontal` | EOG | 100 Hz | 水平眼电，判 R 与 N1 的主要依据 |
| `EMG submental` | EMG | 100 Hz（ST）/ 1 Hz（SC） | SC 为高通–整流–低通后的**包络**，单位 µV rms |
| `Resp oro-nasal` | RESP | 1 Hz | 仅 SC，部分记录缺失 |
| `Temp rectal` | MISC | 1 Hz | 仅 SC，部分记录缺失 |
| `Event marker` | STIM | 1 Hz | 事件标记，读 EDF 时作 stim 通道 |

- 两路 EEG 已是**双极导出**（Fpz−Cz、Pz−Oz），读入后**不要再做重参考**：它们没有乳突 / 耳垂参考可用，`set_eeg_reference()` 会把信号变成无物理意义的组合。
- **通道存在性因文件而异**（呼吸 / 体温可能缺；SC 的 EMG 是 1 Hz 包络而非原始波形）。一律**按通道名取**，不要按索引。
- **单位**：EDF 物理量是 µV，MNE 读入后统一转成 **V**，取数后 ×1e6 才是 µV。

### 3.3 文件命名与配对

```
PSG:        SC4 <ss> <N> <批次>  0        -PSG.edf
Hypnogram:  SC4 <ss> <N> <批次>  <技师>   -Hypnogram.edf
```

- `ss` 为被试编号，`N` 为第几夜（1 / 2），第 7 位是记录批次（SC 有 `E / F / G` 三组，ST 全为 `J`）。
- **配对键是前 7 位**。PSG 的第 8 位恒为 `0`，hypnogram 的第 8 位是评分技师编号（`C / H / J / M / P` 等），**两个文件名并不相同**。用完整文件名或目录顺序配对都会错位，必须按前 7 位匹配。

> 详情请了解[原网页](https://physionet.org/content/sleep-edfx/1.0.0/)


## 4. 标签含义（睡眠分期）

### 4.1 八种原始标记

分期以 EDF+ 注释形式写在 **Hypnogram.edf** 里，每条注释覆盖一个 **30 秒**窗。

| 标记 | 注释原文 | 含义 | 判读要点 |
|---|---|---|---|
| W | `Sleep stage W` | 清醒 | 闭眼时枕区 α（8–13 Hz）占优；EOG 见眨眼 / 快速眼动；EMG 张力高 |
| 1 | `Sleep stage 1` | N1 入睡期 | α 消失，低幅混合频率以 θ（4–7 Hz）为主；慢眼动（SEM）、顶锐波 |
| 2 | `Sleep stage 2` | N2 浅睡 | **睡眠纺锤波**（11–16 Hz，≥0.5 s）与 **K 复合波**；背景低幅混合频率 |
| 3 | `Sleep stage 3` | 慢波睡眠（浅） | 高幅（≥75 µV）、0.5–2 Hz 慢波占该窗 **20%–50%** |
| 4 | `Sleep stage 4` | 慢波睡眠（深） | 同上慢波占该窗 **>50%** |
| R | `Sleep stage R` | REM 快速眼动 | 低幅混合频率 + 快速眼动 + **颏肌电降至整夜最低**；可见锯齿波 |
| M | `Movement time` | 体动时间 | 体动伪迹覆盖、无法判读。**不是睡眠阶段** |
| ? | `Sleep stage ?` | 未评分 | 技术原因（导联脱落、信号不可用）留下的空档 |

三点必须注意：

1. **R&K 与 AASM 不同。** R&K 把慢波睡眠拆成 3 和 4 两期，AASM 合并为 N3（≥20% 慢波）。所以"五分类"里的 N3 = 原始 3 + 4，**合并后无法再拆回去**。
2. **M 与 ? 不是类别。** 它们没有生理含义，既不能当第 6、7 类，也不能当负样本，只能**整窗剔除**。剔除后时间轴会出现空洞，切窗时不要假设相邻窗连续。
3. **W 不止在首尾。** 夜里觉醒会反复出现；且记录从傍晚开始、判读从关灯开始，首尾各有一段长达数小时的清醒。全量入模会让 W 类严重过采样。

### 4.2 本项目口径：五分类

| 类别 | 编号 | 由哪些原始标记合并 |
|---|---|---|
| W | 0 | W |
| N1 | 1 | 1 |
| N2 | 2 | 2 |
| N3 | 3 | **3 + 4** |
| REM | 4 | R |

- `M` 与 `?` 直接丢弃，并记录每个文件丢弃的窗数。
- 编号取 **0–4**。MNE 官方教程的示例映射是 **1–5**（W=1 … R=5），数值不同，**不要混用**；以本表为准，代码里显式写映射字典。
- 类别极不平衡。153 条记录裁剪后共 195,469 窗，实测占比 **W 33.7% / N1 11.0% / N2 35.4% / N3 6.7% / REM 13.2%**，单条记录 672–2,667 窗（中位 1,127）。主指标用**宏 F1**（每类等权），准确率会被 W 与 N2 主导。
- **18 条记录整夜没有 stage 3/4**（如被试 33、34、72、73 的两夜）。这是判读结果本身如此，不是解析错误；训练时可接受，评估时该记录的 N3 召回无定义，宏 F1 需按缺类处理并登记。

> 详情请了解[原网页](https://physionet.org/content/sleep-edfx/1.0.0/)


## 5. 基本使用方法

### 5.1 环境

```bash
pip install mne numpy scipy scikit-learn matplotlib pandas
```

MNE ≥ 1.5 即可读写 EDF+ 注释；本文示例在 MNE 1.13 上验证通过。

### 5.2 最小流程：读 PSG → 挂注释 → 转事件 → 切窗

```python
import mne, numpy as np
from pathlib import Path

ROOT = Path("Sleep-EDF/data/metadata/sleep-cassette")

# ---------- 1. 按前 7 位配对 PSG 与 Hypnogram ----------
stem7 = "SC4001E"
psg_path = next(ROOT.glob(f"{stem7}0-PSG.edf"))
hyp_path = next(ROOT.glob(f"{stem7}?-Hypnogram.edf"))

# ---------- 2. 读信号、读注释 ----------
raw = mne.io.read_raw_edf(psg_path, preload=True,
                          stim_channel="Event marker", verbose="WARNING")
annot = mne.read_annotations(hyp_path)      # 注意：同分期的连续窗是合并注释

# ---------- 3. 首末各只留至多 30 min 清醒 ----------
SLEEP = ("Sleep stage 1", "Sleep stage 2", "Sleep stage 3",
         "Sleep stage 4", "Sleep stage R")   # 边界只认真正的睡眠段
mask = np.isin(np.asarray(annot.description), SLEEP)
onsets = np.asarray(annot.onset)
offsets = onsets + np.asarray(annot.duration)
t0 = max(0.0, onsets[mask].min() - 30 * 60)
t1 = min(raw.times[-1], offsets[mask].max() + 30 * 60)   # 分期图常补齐到 24 h
annot.crop(tmin=t0, tmax=t1, emit_warning=False)

# ---------- 4. 只留两路 EEG，挂注释（不要裁 raw，原因见下）----------
raw.pick(["EEG Fpz-Cz", "EEG Pz-Oz"])
raw.set_annotations(annot, emit_warning=False)

# ---------- 5. 注释 -> 事件（30 s 一块，与分期窗对齐）----------
MAP = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
       "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4}
events, _ = mne.events_from_annotations(
    raw, event_id=MAP, chunk_duration=30.0, verbose="ERROR")
# M 与 ? 不在 MAP 里，会被自动排除

# ---------- 6. 切窗 ----------
EID = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4}
epochs = mne.Epochs(raw, events, event_id=EID,
                    tmin=0.0, tmax=30.0 - 1.0 / raw.info["sfreq"],
                    baseline=None, preload=True, verbose="ERROR")

X = epochs.get_data(copy=True) * 1e6   # (841, 2, 3000)，V -> µV
y = epochs.events[:, -1]
print(X.shape, np.bincount(y, minlength=5))
```

几个容易踩的点：

- **不要 `raw.crop(tmin=t0)` 之后再挂注释。** `crop` 会把 `first_time` 推到 `t0`，而注释的 `onset` 仍是绝对秒数，两者叠加后所有事件都落到数据范围之外，`events_from_annotations` 直接返回 **0 个事件**（实测）。只裁注释、让 `Epochs` 自己按事件时间取段即可。
- **同分期的连续窗是合并注释。** 一条 `Sleep stage W` 可能覆盖 8.5 小时，不能按注释条数估算窗数；统计时要把注释与目标区间**求交后按 30 s 折算**，否则会严重高估。
- **分期图通常补齐到 24 小时，比 PSG 长。** 本条记录 PSG 22.08 h、分期图 24 h，末尾 1.9 h 是补的 `W`/`?`，必须用 `raw.times[-1]` 夹一下。
- **裁剪边界只认真正的睡眠段。** `Sleep stage ?` 与 `Movement time` 不是睡眠，若拿"非 W"当边界，会把尾部整段清醒一起圈进来。
- **`event_id` 要分两个字典。** `events_from_annotations` 接受 `3` 与 `4` 映射到同一个值（合并 N3），但它返回的 `event_id` 含重复值，直接传给 `Epochs` 会报 `duplicate values`。所以第 6 步另建一个无重复的 `EID`。
- **`tmax` 差一个采样点。** 取 `30.0` 会得到 3001 点，用 `30.0 - 1/sfreq` 才是严格 3000 点。
- **不要沿用运动想象的 8–30 Hz 带通。** 慢波在 0.5–4 Hz、K 复合波是宽带瞬态，8 Hz 高通会把 N3 的核心信息滤掉。睡眠侧应保留低频（如 0.3–35 Hz），**这一步必须与其他数据集分开做**。
- **µV 换算**：MNE 输出 V，×1e6 得 µV。慢波的 75 µV 判读阈值是 µV 口径，换算错会让质控阈值全部失真。

### 5.3 先划分、再切窗

顺序错了会造成被试泄漏，这是分工第 1 项的核心要求：

1. **先出被试清单**：按被试编号排序 → 固定种子 `2026` 随机分成 70% / 15% / 15%。
2. **同一人的两夜必须同组**：`13`、`36`、`52` 只有一夜，按唯一被试处理，不要按记录数加权。
3. **再切窗**：清单落盘之后才生成 30 s epoch，并把 `subject_id` 写进样本表。
4. **标准化**：中位数与 IQR 只在**训练被试的信号**上算一次，验证 / 测试沿用，不按单被试重算。

### 5.4 质控清单

| 检查项 | 做法 | 判据 |
|---|---|---|
| 文件完整性 | `SHA256SUMS.txt` | 哈希一致 |
| 配对完整性 | 按前 7 位配对 | 153 PSG ↔ 153 Hypnogram，无孤儿 |
| 通道存在性 | 按名取，缺失即报 | 两路 EEG 必须齐；呼吸 / 体温可缺 |
| 平直 / 饱和 | 逐通道 std 与极值 | std ≈ 0 或贴满量程 → 记坏段 |
| 工频 | 50 Hz 谱峰（欧洲数据） | 明显尖峰 → 需陷波 |
| 注释覆盖 | 分期图覆盖时长 / 记录时长 | < 0.5 → 该文件降级或剔除（实测样例为 1.000） |
| 类别分布 | 逐记录 `bincount` | N1 / REM / N3 为 0 的记录单独标记（实测 18 条缺 N3） |

### 5.5 本地脚本

`scripts/` 下五个脚本，依赖 `mne`、`numpy`、`scipy`、`matplotlib`（`pip install mne numpy scipy matplotlib`）。
数据默认放 `Sleep-EDF/data/`，输出默认写 `Sleep-EDF/outputs/`。

```bash
# 0. 只拉分期图（153 个共约 0.7 MB，不碰 8 GB 的 PSG）
python scripts/fetch_metadata.py --out data/metadata

# 1. 核对分期标签：8 种原始标记 -> 5 类，逐记录统计
python scripts/check_labels.py --data-root data/metadata --metadata-only

# 2. 被试级划分：两夜同组，种子 2026
python scripts/make_splits.py --data-root data/metadata --seed 2026

# 3. 质控 + 样例波形（需 PSG，每条约 48 MB；--max-records 控制量）
python scripts/qc_report.py --data-root data/metadata data/psg --max-records 3

# 4. 读取器自检（--epoch 额外试切一条记录）
python scripts/sleep_edf_io.py --data-root data/metadata data/psg --epoch
```

| 脚本 | 作用 | 产出 |
|---|---|---|
| `sleep_edf_io.py` | 配对、读信号、读注释、按 30 s 切窗 | 被其余脚本复用的库 |
| `fetch_metadata.py` | 只下载 Hypnogram.edf | `data/metadata/` |
| `check_labels.py` | 标签核对与逐记录类别分布 | `outputs/labels_check.csv` |
| `make_splits.py` | 被试级 70/15/15 划分 | `outputs/splits.csv` |
| `qc_report.py` | 通道、平直、工频、覆盖度、样例波形 | `qc_metrics.csv`、`qc_report.md`、`qc_waveform.png` |

**已跑通的结果**（2026-12-07，seed=2026）：

- 153 条记录 / 78 名被试，`13`、`36`、`52` 各只有一夜。
- 标签核对：135 条 `ok`，18 条 `missing_n3`——这些记录**整夜没有 stage 3/4**（不是解析失败，是判读结果本身如此），宏 F1 时必须处理缺类。
- 划分：train 55 人 / 109 夜 / 139,635 窗；val 12 人 / 23 夜 / 28,300 窗；test 11 人 / 21 夜 / 27,534 窗。
- 质控样例（`SC00-1E`）：PSG 22.08 h、分析窗 7.01 h、覆盖度 1.000，两路 EEG 齐备，无平直段，50 Hz 占比 0.16。

### 5.6 与分工交付物的对应

| 分工第 1 项要求的交付物 | 落点 |
|---|---|
| 数据读取脚本 | `scripts/sleep_edf_io.py`（`find_records` / `load_raw` / `epoch_record`） |
| 被试划分清单 | `scripts/make_splits.py` → `outputs/splits.csv` |
| 样例波形与质控报告 | `scripts/qc_report.py` → `qc_waveform.png`、`qc_report.md` |

> 详情请了解[原网页](https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html)


## 6. 统一事项 vs 本数据集独立事项

> 本节只做**归属划分**，不规定具体参数；参数由负责统一事项的同学定稿后回填。

**可统一处理（留给后续分工统一负责，各数据集 README 不重复展开）**

- 目录约定、数据落盘位置、`.gitignore` 规则
- EDF 读取封装、µV 单位换算、100 Hz 采样率口径（SC / ST 原生即 100 Hz，无需重采样）
- 被试级划分脚本与清单字段（`subject_id / dataset / split / nights / n_epochs`），种子 `2026`
- 训练集全局中位数 / IQR 标准化的实现
- 评估指标（宏 F1、逐类召回、Cohen's κ）、置信区间与重抽样实现
- 样本表 schema、日志与随机种子管理

**本数据集独立事项（必须在 Sleep-EDF 内部处理，不能套用其他数据集的做法）**

- 睡眠分期标签体系：8 类原始标记 → 5 类映射，`M` / `?` 剔除
- 30 s 窗与 hypnogram 对齐、首末清醒各裁剪至多 30 min
- 只用两路 EEG（EOG / EMG 不作输入），不做重参考
- 保留低频的滤波策略（**与运动想象的 8–30 Hz 相反**）
- 按"人–夜"分组：同一被试的两夜必须同组
- 逐文件类别分布与注释覆盖率质控（N1 / REM 缺失是常态）

**一句话原则**：格式、单位、划分、指标、标准化属于统一层；标签语义、窗长、频带、通道取舍属于数据集层。后者一旦被"统一"，睡眠分期就失效了。


## 7. 引用

**数据集**

> Kemp, B. (2013). Sleep-EDF Database Expanded (version 1.0.0). PhysioNet. DOI: 10.13026/C2X676

**原始论文（R&K 判读与慢波微连续性）**

> Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., & Oberyé, J. J. L. (2000). Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Transactions on Biomedical Engineering*, 47(9), 1185–1194. DOI: 10.1109/10.867928

**判读规范**

> Rechtschaffen, A., & Kales, A. (1968). *A Manual of Standardized Terminology, Techniques and Scoring System for Sleep Stages of Human Subjects*. UCLA Brain Information Service, Brain Research Institute.
