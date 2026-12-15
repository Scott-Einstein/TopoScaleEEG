# EEGMMIDB 运动想象分类

从项目根目录执行 `bash motor_imagery/run.sh`。本机使用 /data/qia/miniconda3/envs/cellpose/bin/python、PyTorch 2.5.1+cu121、NumPy 2.2.6、SciPy 1.15.3。MNE 1.8.0 及辅助依赖位于 experiments/mi/lib。默认使用 GPU 0，可用 CUDA_VISIBLE_DEVICES 覆盖。所有相对路径均从项目根目录起算。

脚本复用 experiments/mi/mi.npz 和 results 中已有的 *.done.json 所对应的权重，重新生成评估结果。如需重新训练，先为已有 results 目录换名保存。下载脚本只获取 PhysioNet EEGMMIDB 1.0.0 的 R04、R08、R12，fetch_remaining.py 是可选的下载补充工具。原始数据和结果由本地 .git/info/exclude 排除。

## 协议

使用 split/motor_split.csv，将 ssl_train 和 ssl_val 合并为下游训练集，保留独立 val、test。EEGMMIDB/outputs/splits.csv 与此划分不同。原始数据来自 https://physionet.org/content/eegmmidb/1.0.0/ ，使用官方 SHA-256 清单核验。保留原始参考，按实际采样率重采样至 100 Hz，全记录 FIR 8–30 Hz 滤波，截取提示后 [1,3) 秒。T1 左手编码为 0，T2 右手编码为 1。按 backbone/best_encoder.pt 的 motor 通道排序，微伏信号减去中位数 −4.608407 再除以 IQR 46.506766。109 人共 4918 个试次。训练、验证、测试分别为 76/16/17 人，对应 3421/732/765 个试次。

## 训练与评估

MI-01 随机初始化，MI-02 冻结第 46 轮预训练编码器并缓存特征，MI-03 全量微调。三者使用全局均值、LayerNorm、Dropout 和线性层。MI-04 保留通道后拼接。MI-05 拼接左右运动区及其差值。MI-06 在 MI-05 上增加 MNE standard_1020 模板坐标和距离偏置。MI-03 至 06 全量微调，保持共享编码器源码不变。

种子 2026，批量 64，BF16 混合精度，交叉熵，AdamW，权重衰减 0.01，梯度范数上限 1。随机编码器学习率 0.0003，预训练编码器 0.00001，分类头 0.001。每组 6 至 12 轮，连续 4 轮无提升后早停。按验证平衡准确率选轮次及模型，同分取验证损失更低者。确定模型后统一测试。results 目录中 pt 为最佳权重，jsonl 为逐轮日志，测试 CSV 按记录内事件顺序保存。summary.json 和 report.md 汇总结果。

附加对照 power.py 在已归一化信号上做局部拉普拉斯空间滤波，比较左右 5 对电极的 8–13、13–20、20–30、8–30 Hz 对数功率，训练集标准化后拟合岭回归分类器。结果见 power.json，参数见 power.npz。该对照单独评估，不参与六个模型的选择。
