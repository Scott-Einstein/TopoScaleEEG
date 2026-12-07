# EEGMMIDB (EEG Motor Movement/Imagery Dataset) 数据集获取方式及使用说明

**版本**: 1.0.0 | **发布**: 2009-09-09 | **许可**: Open Data Commons Attribution v1.0


## 1. 数据集描述

EEGMMIDB 是由 BCI2000 团队（Wadsworth Center 与 University of Tübingen 合作）采集并贡献给 PhysioNet 的公开脑电数据集，专为脑机接口（BCI）、运动执行与运动想象解码研究设计。

**核心规格**：

| 属性 | 值 |
|---|---|
| 受试者 | 109 名健康志愿者（S001–S109） |
| 通道数 | 64 通道头皮 EEG，国际 10-10 系统 |
| 采样率 | 160 Hz |
| 记录格式 | EDF+（含注释通道），配对应的 `.event` 文件 |
| 每人记录数 | 14 次 run（R01–R14） |
| 总记录数 | 约 1,500+ 条，单条时长 1–2 分钟 |
| 压缩后大小 | ~1.9 GB；解压后 ~3.4 GB |

每位受试者的 14 次 run 结构如下：

| Run | 时长 | 任务类型 |
|---|---|---|
| R01 | 1 min | 基线，睁眼 |
| R02 | 1 min | 基线，闭眼 |
| R03, R07, R11 | 2 min | **执行**单侧握拳（左/右） |
| R04, R08, R12 | 2 min | **想象**单侧握拳（左/右） |
| R05, R09, R13 | 2 min | **执行**双侧握拳 / 双侧脚动 |
| R06, R10, R14 | 2 min | **想象**双侧握拳 / 双侧脚动 |

前两个 run 为静息基线，用于对照分析；后 12 个 run 为 4 种任务条件的 3 次重复，覆盖了实际运动与运动想象两种模态，以及单侧（左/右）与双侧（手/脚）两种任务结构。


## 2. 事件标记（Annotation）说明

EEG 数据的事件通过注释通道编码，共三种标记：**T0（静息）** 、**T1** 和 **T2**。T1 与 T2 的含义随 run 类型而变化，**必须结合 run 号解读**。

| Run 类型 | T0 | T1 | T2 |
|---|---|---|---|
| 单侧握拳（R03/04/07/08/11/12） | 静息 | **左拳**运动/想象开始 | **右拳**运动/想象开始 |
| 双侧手足（R05/06/09/10/13/14） | 静息 | **双拳**运动/想象开始 | **双脚**运动/想象开始 |

每个运动 run 通常包含约 15 个 trial，每个 trial 的主动阶段约 **4 秒**，之后有约 4 秒的休息期。在单次 run 中，T0 约出现 15 次，T1 与 T2 各出现 7–8 次。

> **注意**：EDF+ 文件的注释通道已内嵌事件标记，`raw.annotations` 可直接读取；`.event` 文件只是同一事件信息的冗余副本，**无需额外加载**。


## 3. 获取数据

**目标**：从 [PhysioNet](https://www.physionet.org/content/eegmmidb/1.0.0/) 下载 eegmmidb 1.0.0 全量数据，解压后在本地得到 `eegmmidb-1.0.0/files/`（约 3.4 GB），第 4 节的代码即可直接读取。

> 也可以不预先下载到本地：直接采用 4.2 给出的 MNE 自动下载写法，在 Python 脚本中按需拉取所需受试者与 run。

**步骤 1：下载压缩包**（约 1.9 GB）

```bash
curl -L -o eegmmidb-1.0.0.zip \
  https://physionet.org/content/eegmmidb/get-zip/1.0.0/
```

**步骤 2：解压**（解压后约 3.4 GB）

```bash
unzip eegmmidb-1.0.0.zip
```

```powershell
# Windows PowerShell 等价写法
Expand-Archive -Path eegmmidb-1.0.0.zip -DestinationPath .
```

**步骤 3：确认结果**

```bash
ls eegmmidb-1.0.0/files/S001/S001R01.edf
```

能列出该文件即表示数据已就位，目录结构如下：

```
eegmmidb-1.0.0/files/
├── RECORDS / ANNOTATORS / wfdbcal / SHA256SUMS.txt
├── 64_channel_sharbrough.png / .pdf
├── S001/    S001R01.edf … S001R14.edf（每个记录配同名 .event）
└── …        S109/
```

**关键提示**

- 预留约 **5.5 GB** 磁盘（1.9 GB 压缩包 + 3.4 GB 解压内容）；解压成功后 ZIP 可删除。
- 下载中断时重跑同一命令并加 `-C -`，即可断点续传。
- 数据为约 3,000 个小文件，请放在本地磁盘，不要放在 OneDrive 等同步目录。


## 4. 使用说明

### 4.1 环境准备

```bash
pip install mne numpy scipy scikit-learn matplotlib
```

MNE-Python ≥ 1.5.0 即可满足基本读写、滤波、分段和可视化需求。

**前提**：需先按第 3 节完成数据获取与解压，并把示例中的 `DATA_ROOT` 指向数据实际存放位置；若尚未下载，也可跳过手工准备，改用 4.2 给出的 MNE 自动下载写法。

### 4.2 最小工作流：加载、分段、提取事件

以下示例以受试者 1 的单侧握拳运动想象 run（R04/R08/R12）为例，展示从 EDF 加载到生成 epoch 的完整流程。

```python
import mne
import numpy as np
from pathlib import Path

# ---------- 1. 读取数据（DATA_ROOT 按实际存放路径修改）----------
DATA_ROOT = Path("EEGMMIDB/eegmmidb-1.0.0/files")
raw = mne.io.read_raw_edf(
    DATA_ROOT / "S001" / "S001R04.edf",
    preload=True, verbose="WARNING",
)

# ---------- 2. 事件提取 ----------
# T1 -> 左拳，T2 -> 右拳（单侧握拳 run 的映射）
events, event_id = mne.events_from_annotations(
    raw, event_id={"T1": 1, "T2": 2}, verbose="ERROR"
)

# ---------- 3. 预处理（示例：带通 + 重参考）----------
raw.filter(8., 30., fir_design="firwin", skip_by_annotation="edge")
raw.set_eeg_reference("average", projection=False, verbose=False)

# ---------- 4. 分段（运动想象主动阶段）----------
# 以事件为起点，取 0.5–3.5 s（避开视觉 cue 的瞬态响应）
epochs = mne.Epochs(
    raw, events, event_id=event_id,
    tmin=0.5, tmax=3.5, baseline=None,
    preload=True, verbose="ERROR",
)

X = epochs.get_data(copy=True)   # shape: (n_epochs, n_channels, n_times)
y = epochs.events[:, -1]          # 1 = 左拳，2 = 右拳

print(f"Epochs: {X.shape}, labels: {np.unique(y)}")
```

若尚未准备本地整包、希望由 MNE 按需自动拉取，可把第 1 步替换为：

```python
from mne.datasets import eegbci
raw_fnames = eegbci.load_data(subjects=1, runs=[4])
raw = mne.io.read_raw_edf(raw_fnames[0], preload=True, verbose="WARNING")
```

关键点：

- **事件映射必须与 run 类型匹配**：R04/R08/R12 中 T1=左拳、T2=右拳；若使用 R05/R09/R13（双侧手足执行），T1=双拳、T2=双脚，需要在 `event_id` 中相应调整。
- **基线 run 的处理**：R01/R02 只有 T0 标记，通常不用于任务分类，而是作为静息参考，用于 ERD/ERS 的基线对比或伪迹参考。
- **采样率 160 Hz** 相对较低，滤波截止频率应避免超过 Nyquist（80 Hz），运动想象常用的 mu（8–13 Hz）和 beta（13–30 Hz）频段完全在可用范围内。

### 4.3 批量处理多名受试者（本地整包）

> 前提：已按第 3 节下载并解压数据，且 `DATA_ROOT` 指向实际存放位置；若只下载了部分受试者，循环中的 `if not fname.exists(): continue` 会自动跳过缺失文件，无需改代码。

```python
from pathlib import Path
import mne

DATA_ROOT = Path("EEGMMIDB/eegmmidb-1.0.0/files")   # 按实际存放路径修改
runs_mi = [4, 8, 12]              # 单侧握拳想象
all_epochs = []

for subj in range(1, 110):        # S001–S109
    for run in runs_mi:
        fname = DATA_ROOT / f"S{subj:03d}" / f"S{subj:03d}R{run:02d}.edf"
        if not fname.exists():
            continue
        try:
            raw = mne.io.read_raw_edf(fname, preload=True, verbose="WARNING")
            raw.filter(8., 30., fir_design="firwin", skip_by_annotation="edge")
            events, eid = mne.events_from_annotations(
                raw, event_id={"T1": 1, "T2": 2}, verbose="ERROR"
            )
            if len(events) == 0:
                continue
            ep = mne.Epochs(raw, events, eid, tmin=0.5, tmax=3.5,
                            baseline=None, preload=True, verbose="ERROR")
            all_epochs.append(ep)
        except Exception as e:
            print(f"S{subj:03d} R{run:02d} skipped: {e}")

# 拼接所有受试者的 epoch（需确保通道顺序一致）
X = mne.concatenate_epochs(all_epochs)
print(X)
```

若改由 MNE 按需自动下载（不依赖本地整包），可将循环体中的 `fname` 构造替换为：

```python
from mne.datasets import eegbci
fnames = eegbci.load_data(subjects=subj, runs=runs_mi, verbose="ERROR")
for fname in fnames:
    ...
```

### 4.4 使用 `.event` 文件的注意事项

EDF+ 注释通道已包含完整事件信息，MNE 的 `events_from_annotations` 可以直接工作，**不需要**额外读取 `.event` 文件。只有在使用 BioSig 或某些旧版工具链时，如果出现事件加载异常，才需要检查 `.event` 文件或升级 BioSig 至 3.8.1 以上。

### 4.5 常见任务设计参考

| 任务 | 使用 run | 标签映射 |
|---|---|---|
| 左拳 vs 右拳（想象） | R04, R08, R12 | T1 → 左，T2 → 右 |
| 左拳 vs 右拳（执行） | R03, R07, R11 | T1 → 左，T2 → 右 |
| 双拳 vs 双脚（想象） | R06, R10, R14 | T1 → 双拳，T2 → 双脚 |
| 双拳 vs 双脚（执行） | R05, R09, R13 | T1 → 双拳，T2 → 双脚 |
| 运动执行 vs 运动想象 | R03/07/11 vs R04/08/12 | 同侧标签合并后对比 |

运动想象 BCI 中最常用的二分类设置是 **左拳想象 vs 右拳想象**（R04/R08/R12），基线对比通常以 run 内的 T0 段或独立的 R01（睁眼）作为参考。


## 5. 引用

使用本数据集时，请同时引用数据集本身和 BCI2000 方法论文献：

**数据集**：
> Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet. RRID:SCR_007345. DOI: 10.13026/C28G6P

**方法论文（BCI2000 系统）** ：
> Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., & Wolpaw, J.R. (2004). BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043. DOI: 10.1109/TBME.2004.827072

**PhysioNet 平台引用**（PhysioNet 建议）：
> Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. DOI: 10.1038/s44360-026-00096-z


## 6. 相关资源

| 资源 | 链接 |
|---|---|
| PhysioNet 官方页面 | https://physionet.org/content/eegmmidb/1.0.0/ |
| MNE-Python 数据集 API | `mne.datasets.eegbci`（`load_data`, `data_path`） |
| OpenNeuro BIDS 镜像 | ds004362（CC0） |
| Mendeley 结构化版本（MATLAB/CSV） | DOI: 10.17632/dpmtgrn8d8.4 |
| BCI2000 项目 | https://www.bci2000.org/ |
| 运动想象分析流水线（参考实现） | https://github.com/ram-p-narayanan/eeg-motor-imagery-analysis |


**README 结束**。如有具体任务（如特定分类范式的分段参数、跨被试泛化策略）需要进一步细化，可在此框架基础上补充。