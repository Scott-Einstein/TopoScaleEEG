## 数据集概况

这是 [nm000338](https://nemar.org/dataset/nm000338)（Lee et al. 2019 运动想象数据集，配套 OpenBMI 工具箱）。数据由54名健康被试的左右手抓握想象组成，分两天完成两个session，包含62个EEG通道和4个EMG通道，采样率1000 Hz。

## 下载方式

整个数据集约121.2 GB，超过网页一键打包的100 GB上限，因此需要用以下直接下载方式：

1. **NEMAR CLI（推荐）**：安装 nemar-cli 后运行 `nemar dataset download nm000338`，支持断点续传。
2. **只下载部分被试**：例如 `nemar dataset download nm000338 --subjects sub-01,02`，也可以按 `--sessions`、`--tasks` 过滤。
3. **DataLad 或 git-annex**：`datalad clone https://github.com/nemarDatasets/nm000338` 后进入目录执行 `datalad get .`。
4. **wget/curl**：先从清单文件生成下载链接列表，再用 `wget -xc -i urls.txt` 批量下载。断点续传对直接下载的支持取决于文件的存储类型。

默认会跳过 `stimuli/` 和 `derivatives/` 目录，需要时加上 `--stimuli --derivatives`。

## 如何下载 nemar-cli

直接参考官方安装指南： https://docs.nemar.org/cli/getting-started/installation/

## 你可能需要：安装 github cli:

```bash
winget install GitHub.cli
```

## 你可能需要：安装 nemar-py:

如果无法用 nemar-cli 下载数据集，可以尝试使用 nemar-py：
```bash
pip install nemar-py[datalad]
```
用 nemar-py 下载数据集：(记得把 nemar-py 添加到环境变量中)
```bash
nemar-py download nm000338
```
或者
```bash
nemar-py download nm000338 -o D:\NEMAR_Datasets\nm000338
```

## 使用注意

- **许可证**：GPL-3.0，再分发和衍生使用需遵守其条款。
- **引用格式**（英文原文）：
  Min-Ho Lee, O-Yeon Kwon, Yong-Jeong Kim, Hong-Kyung Kim, Young-Eun Lee, John Williamson, Siamac Fazli, Seong-Whan Lee (2026) Lee et al. 2019 (Motor Imagery) — EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy (v1.0.5). NEMAR. https://doi.org/10.82901/nemar.nm000338
