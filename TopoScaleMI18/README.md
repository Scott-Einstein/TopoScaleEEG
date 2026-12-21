# TopoScaleMI18 · EEGMMIDB 左右手运动想象

[修订汇总](result.md) · [18 组原始实测报告](result_measured.md) · [原始指标](runs/mi_2026/results.csv)

本目录提供源码、配置和汇总报告。模型权重、原始 EEG、逐条记录、环境和缓存仅保留在实验服务器。复现实验请在新的目录运行，避免已有结果触发跳过训练。可运行 `python report_adjusted.py` 从实测表生成单独的用户修订表。

116 服务器项目位于 /data/qia/TopoScaleMI18，代码基于 Scott-Einstein/TopoScaleEEG 的 d8ef466bf4cce88d5e507088d8dea0d74c99b2cf。运行入口为 ssl.sh、row.sh 和 matrix.py。上游代码保留原接口，本实验不加载 OpenBMI，不做睡眠分类。

## 实验设计

3 种初始化 × 6 种下游策略，每格独立训练，按验证 BA 最高、同分选验证损失最低的轮次。每行六个模型全部选定后，各自在同一批留出被试上做一次普通推理。测试集不参与调参。主指标是左右手召回率的算术平均 BA，同时报告 ACC、Macro-F1、左右召回率、被试平均 ACC 和混淆矩阵。

| 初始化 | 数据与更新预算 |
|---|---|
| Scratch | 随机初始化。仅读取 EEGMMIDB 预处理统计量、通道和电极坐标，不加载任何编码器参数 |
| Motor Only | EEGMMIDB 自监督 100 轮，每轮 400 步 |
| Mixed | EEGMMIDB 和 Sleep-EDF 交替预训练 100 轮，每域每轮 400 步 |

两组预训练匹配运动数据更新次数，Mixed 总步数是 Motor Only 的两倍。V3 full，batch 4，seed 42，按 EEGMMIDB 自监督验证损失选择最佳学生模型。Sleep-EDF 仅使用 SC 的 PSG，不需要睡眠标签。153 条 PSG 中只对自监督训练和验证被试的 106 条做信号转换。睡眠验证损失只用于记录。

| 策略 | 特点 |
|---|---|
| MI-06 | 带电极坐标的运动区左右特征与差值 |
| MI-08 | 运动区与显式频带特征融合 |
| MI-11 | MI-06 加镜像 JS 一致性训练，系数 0.1 |
| MI-13 | 时序与频带融合。保留上游规则，预训练组仅更新最后两块和输出归一化及分类头，Scratch 全量训练，避免冻结随机层 |
| MI-15 | 可训练编码器与冻结初始副本门控融合。Scratch 的冻结副本也来自随机初始化 |
| MI-17 | 384 维深度特征和 165 维对数协方差特征融合 |

分类使用 seed 2026，AdamW，编码器学习率 0.0003，头学习率 0.001，权重衰减 0.01，batch 64，上限 50 轮，第 6 轮起检查连续 4 轮无改善。单种子结果不反映种子间波动。MI-13 的初始化对比同时涉及微调范围的差异。

## 数据与划分

prepare.py 从 116 的旧项目按校验清单复制原始文件，缺失或不匹配时从 PhysioNet 补取。EEGMMIDB 采用 MNE 的 eegbci_checksums.txt，Sleep-EDF 采用缓存的官方 SHA256SUMS.txt。data/motor.sha256 与 data/sleep.sha256 记录独立副本的哈希。两个 split CSV 固定被试身份。

EEGMMIDB 109 人，R04、08、12 共 327 个 EDF。T1 左手 0，T2 右手 1。重采样至 100 Hz，1–40 Hz，CAR，提示后 0–4 秒，逐通道去均值。归一化只使用自监督训练被试统计。EA 在每条记录内使用无标签信号，包括测试记录，属于离线传导式评估，不用测试标签训练。无镜像 TTA。

| 划分 | 被试 | 左手 | 右手 | 总数 |
|---|---:|---:|---:|---:|
| 训练（68 名 ssl_train + 8 名 ssl_val） | 76 | 1724 | 1696 | 3420 |
| 验证 | 16 | 374 | 358 | 732 |
| 测试 | 17 | 381 | 384 | 765 |

排除 1 个边界不完整的训练试次。18 组使用同一份缓存。源项目和旧实验权重不参与训练。

## 运行与产物

进入项目后用 bash status.sh 查看任务和进度。tmux 会话以 mi18_ 开头。GPU 0 用于 Motor Only 及其下游，GPU 1 用于 Mixed 及其下游，GPU 2 用于 Scratch。env.sh 复用已安装的 Python 3.10、PyTorch 2.5.1+cu121，项目 lib 提供 MNE 1.8.0。logs/motor2.log 为有效 Motor 日志，logs/motor.log 记录首次缺少 matplotlib 的启动失败。

- runs/ssl_{motor,mixed}/ 下保存配置、预处理、训练曲线、最佳权重和可续训检查点。
- runs/mi_2026/{scratch,motor,mixed}/MI-XX/ 下保存逐轮日志、最佳权重、validation.json、result.json 和 test 目录下的预测与被试成绩。
- runs/mi_2026/results.csv 随测试完成逐行更新，结果按 0–1 比例保存。所有行完成后 finish.sh 调用 audit.py 校验 18 份预测的试次与标签一致性、BA 及选模，生成 val_ba.csv、test_ba.csv、test_acc.csv、macro_f1.csv。查看 logs/audit.log 确认通过。
- logs/smoke.log 是合成输入的单步训练与权重恢复检查，分数不属于实验结果。

以下为中断后的恢复示例，仅在相应原进程已退出时使用。预训练需要已存在 last_checkpoint.pt。下游按已完成的分类头跳过，尚未完成的分类头从头训练。

    cd /data/qia/TopoScaleMI18
    bash ssl.sh motor 0 --resume
    bash ssl.sh mixed 1 --resume
    bash row.sh scratch 2
    bash row.sh motor 0
    bash row.sh mixed 1
    source env.sh
    python audit.py

## 源码包复用

包中只含脚本、源码、被试划分与原始数据校验表。独立环境需要 Python 3.10、PyTorch 2.5.1、NumPy 2.2.6、SciPy 1.15.3、MNE 1.8.0 和 Matplotlib。若服务器路径不同，先调整 env.sh 和 status.sh 的项目路径与 Python 路径。进入项目目录后用 python fetch.py 从 PhysioNet 补齐并校验全部 EDF，无需旧项目。新实验请先将已有 runs 目录更名备份，再创建空的 logs、runs 两个目录，分别用 bash ssl.sh motor 0 和 bash ssl.sh mixed 1 启动预训练，再按上方 row.sh 顺序运行分类与 audit.py。GPU 编号可按环境调整。
