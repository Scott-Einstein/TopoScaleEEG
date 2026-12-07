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

- **被试**：54 名健康被试（24–35 岁，男 29 / 女 25），每人间隔数日完成 **2 个 session**
- **采集**：62 导 EEG + 4 导 EMG，BrainAmp 放大器，**1000 Hz** 采样，鼻尖参考、AFz 接地，阻抗 < 10 kΩ
- **规模**：每个 session 100 个 trial（训练 / 测试各半、左右手均衡），两个 session 合计 **200 个 trial**，左右手各 100
- **单 trial 时序**：注视十字 3 s → 箭头提示后执行 **4 s 抓握想象** → 空屏 6 ± 1.5 s
- **附加数据**：静息态 EEG、伪迹记录（眨眼 / 眼动 / 咬牙 / 手臂发力）以及心理生理状态问卷
- **格式**：原始发布为 MATLAB `.mat`，NEMAR 版本已整理为 **BIDS** 结构
- **基准结果**：MI 平均解码准确率 71.1% ± 0.15，BCI 文盲率 53.7%（ERP、SSVEP 分别为 96.7% / 95.1% 与 11.1% / 10.2%）

## 标签含义

- 二分类运动想象：`left_hand`（左手抓握想象）与 `right_hand`（右手抓握想象）
- NEMAR 的 BIDS 事件标注中，**`left_hand` 取值 2、`right_hand` 取值 1**；原始 GigaDB 版本以 1 / 2 编码类别，实际使用请以事件文件为准
- 事件为视觉箭头提示（视觉模态、同步呈现），trial 区间标注为 [0, 4] s

## 使用方法

工具箱 v3.0 按模块组织：

- `Examples`：`run_MI` / `run_ERP` / `run_SSVEP` 入门脚本
- `BMI_modules`：预处理、特征提取、交叉验证、LDA 训练、数据加载、在线 / TCP-IP、可视化
- `GUI module`：OpenMI2、OpenSSVEP、new_p300
- `Paradigm`：基于 Psychtoolbox 的刺激呈现
- `GigaScience`：论文复现代码

典型流程：**加载数据 → 带通滤波与分段 → CSP / FBCSP / 对数方差特征 → LDA 分类 → 被试内或跨 session 交叉验证**。若只想做算法基准对比，也可用 MOABB 的 `Lee2019_MI` 直接读取。

> 详情请了解[原网页](https://github.com/PatternRecognition/OpenBMI)

## 许可与引用

数据与代码遵循 **GPL-3.0**，再分发和衍生使用需遵守其条款。

论文：Lee et al., *GigaScience* 2019, doi:10.1093/gigascience/giz002；数据版本 DOI：10.82901/nemar.nm000338。

引用格式（英文原文）：

> Min-Ho Lee, O-Yeon Kwon, Yong-Jeong Kim, Hong-Kyung Kim, Young-Eun Lee, John Williamson, Siamac Fazli, Seong-Whan Lee (2026) Lee et al. 2019 (Motor Imagery) — EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy (v1.0.5). NEMAR. https://doi.org/10.82901/nemar.nm000338

> 详情请了解[原网页](https://nemar.org/dataset/nm000338?v=v1.0.5)
