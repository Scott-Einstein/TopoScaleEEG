# EEGMMIDB (EEG Motor Movement/Imagery Dataset) 使用说明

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

### 3.1 数据集体积与获取方式

**由于数据集过大（1.9G，解压后约3.4G），请自行下载，具体方式有：**

| 方式 | 适用场景 | 体积 |
|---|---|---|
| ① 官方整包下载（推荐） | 需要全部 109 名受试者 | 压缩包 **~1.9 GB**，解压后 **~3.4 GB** |
| ② 按受试者分包下载 | 只需部分受试者（如 S001–S010） | 单人约 18 MB（14 个 run） |
| ③ MNE-Python 自动下载 | 先跑通流程、按需取数 | 按 run 增量拉取，缓存在 `~/mne_data` |
| ④ 镜像与替代格式 | 需要 BIDS / MATLAB / CSV 版本 | 视镜像而定（见 3.5） |

官方整包下载地址（EDF+ 格式，含 `RECORDS`、`ANNOTATORS`、`wfdbcal` 与电极蒙太奇等辅助文件）：

```
https://physionet.org/static/published-projects/eegmmidb/eeg-motor-movementimagery-dataset-1.0.0.zip
```

对应页面为 `https://physionet.org/content/eegmmidb/1.0.0/`，可在 "Files" 区域查看文件清单或按受试者子目录（`S001/` … `S109/`）单独下载。

> **磁盘预留**：下载 + 解压的峰值占用约 **5.5 GB**（1.9 GB 压缩包 + 3.4 GB 解压内容）。空间紧张时可解压完成后删除 zip；数据解压后约 1,500+ 个小文件，务必放在本地磁盘而非同步盘。

### 3.2 Windows 系统获取步骤

以下命令在 **PowerShell**（Windows 10/11 自带）中执行，可在任意磁盘空间充足的目录下运行，下面以项目根目录 `TopoScaleEEG/` 为例。

**步骤 1：创建目录并下载（约 1.9 GB，视带宽需数分钟至数十分钟）**

```powershell
New-Item -ItemType Directory -Force -Path EEGMMIDB | Out-Null
Set-Location EEGMMIDB

# curl.exe 为 Windows 10 1803+ 自带；-L 跟随重定向，-C - 支持断点续传
curl.exe -L -C - -o eegmmidb-1.0.0.zip `
  https://physionet.org/static/published-projects/eegmmidb/eeg-motor-movementimagery-dataset-1.0.0.zip
```

**步骤 2：校验完整性（可选，但推荐）**

```powershell
# 文件大小应约为 1.9 GB（约 2,000,000,000 字节量级）
Get-Item eegmmidb-1.0.0.zip | Select-Object Name, Length
Get-FileHash eegmmidb-1.0.0.zip -Algorithm SHA256
```

**步骤 3：解压（约 3.4 GB）**

```powershell
# 方式 A：PowerShell 内置，无需额外软件
Expand-Archive -Path eegmmidb-1.0.0.zip -DestinationPath . -Force

# 方式 B：已安装 7-Zip 时更快
# & "C:\Program Files\7-Zip\7z.exe" x eegmmidb-1.0.0.zip -o. -y
```

完成后应存在 `EEGMMIDB\eegmmidb-1.0.0\files\S001\S001R01.edf`，即表示获取成功。

**Windows 注意事项**：

- PowerShell 5.1 的 `Invoke-WebRequest` 下载大文件极慢且占用内存，**请优先使用 `curl.exe`**；若系统缺少 `curl.exe`，可用浏览器打开上面的下载地址另存到 `EEGMMIDB\` 目录。
- 不要将数据放在 OneDrive、坚果云等同步目录内——1,500+ 个 EDF 小文件会触发大量同步，显著拖慢解压与读取。
- `Expand-Archive` 解压上万个小文件需数分钟至十几分钟，属正常现象，请勿中途关闭窗口。
- 若改用 7-Zip / WinRAR，请选择"解压到当前文件夹"，避免多出一层嵌套目录导致路径不匹配。

### 3.3 Linux / macOS 系统获取步骤

```bash
# 步骤 1：创建目录并下载（-c 支持断点续传）
mkdir -p EEGMMIDB && cd EEGMMIDB
wget -c -O eegmmidb-1.0.0.zip \
  https://physionet.org/static/published-projects/eegmmidb/eeg-motor-movementimagery-dataset-1.0.0.zip

# 若使用 curl 替代：
# curl -L -C - -o eegmmidb-1.0.0.zip <同上 URL>

# 步骤 2：校验（可选）
ls -lh eegmmidb-1.0.0.zip
sha256sum eegmmidb-1.0.0.zip

# 步骤 3：解压到当前目录
unzip -q eegmmidb-1.0.0.zip -d .

# 缺少 unzip 时：Ubuntu/Debian 用 sudo apt install unzip；
# CentOS/RHEL 用 sudo yum install unzip；macOS 可用 ditto -x -k eegmmidb-1.0.0.zip .
```

**Linux 注意事项**：

- 无图形界面的服务器上，建议在 `tmux` / `screen` 会话中执行下载，避免 SSH 断连中断；中断后重新执行 `wget -c` 即可续传。
- PhysioNet 对并发连接有速率限制，**不要用多线程/多进程并行下载整包**，否则可能被限速甚至拒绝；确需并行请按受试者目录分批进行。
- 解压后可用 `cd eegmmidb-1.0.0/files && sha256sum -c SHA256SUMS.txt` 逐个校验（文件较多，耗时较长）。
- 若解压出的目录为只读，执行 `chmod -R u+w eegmmidb-1.0.0` 便于后续处理。

**只下载部分受试者**（两系统通用）：把整包地址换成受试者目录即可，例如仅取 S001：

```bash
# Linux：递归下载 S001 目录（--cut-dirs=3 去掉 files/eegmmidb/1.0.0 三层前缀）
wget -r -N -c -np -nH --cut-dirs=3 \
  https://physionet.org/files/eegmmidb/1.0.0/S001/ \
  -P EEGMMIDB/eegmmidb-1.0.0/files/
```

```powershell
# Windows：逐文件下载 S001 的 14 个 run
$base = "https://physionet.org/files/eegmmidb/1.0.0/S001"
$dest = "EEGMMIDB\eegmmidb-1.0.0\files\S001"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
1..14 | ForEach-Object {
    $run = "S001R{0:D2}" -f $_
    curl.exe -L -C - -o "$dest\$run.edf"       "$base/$run.edf"
    curl.exe -L -C - -o "$dest\$run.edf.event" "$base/$run.edf.event"
}
```

### 3.4 通过 MNE-Python 自动下载

MNE 内置了 `mne.datasets.eegbci` 模块，可在首次调用时自动从 PhysioNet 拉取数据并缓存到本地（默认 `~/mne_data`，可通过环境变量 `MNE_DATASETS_EEGBCI_PATH` 改到空间充足的其他磁盘）：

```python
from mne.datasets import eegbci

# 下载受试者 1 的指定 run（返回本地文件路径）
raw_fnames = eegbci.load_data(subjects=1, runs=[3, 7, 11])
```

> 该接口按"受试者 + run"逐个下载，不会一次性拉取 1.9 GB 整包，适合按需取数；若需全量数据（109 人 × 14 run），仍建议用 3.2 / 3.3 的整包方式，避免逐文件请求的低效与限速风险。

### 3.5 镜像与替代格式

- **OpenNeuro BIDS 镜像**（ds004362）：CC0 许可，BIDS 目录结构，适合 BIDS 生态工具链。
- **Mendeley Data 结构化版本**：将原始数据整理为 MATLAB `.mat` 和 CSV 格式，便于非 EDF 用户直接加载。
- **Hugging Face 镜像**：`raei/Schalk-2009-EEGMotorMovementImagery`，保持原始目录结构不变。


## 4. 使用说明

### 4.1 环境准备

```bash
pip install mne numpy scipy scikit-learn matplotlib
```

MNE-Python ≥ 1.5.0 即可满足基本读写、滤波、分段和可视化需求。

**前提**：需先按第 3 节完成数据获取与解压，并把示例中的 `DATA_ROOT` 指向数据实际存放位置；若尚未下载，也可直接跳过手工准备，改用 3.4 的 MNE 自动下载方式（下文示例中已给出等价写法）。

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

> 前提：已按 3.2 / 3.3 下载并解压数据，且 `DATA_ROOT` 指向实际存放位置；若只下载了部分受试者，循环中的 `if not fname.exists(): continue` 会自动跳过缺失文件，无需改代码。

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