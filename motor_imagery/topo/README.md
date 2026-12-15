# EEGMMIDB 空间坐标配对续训

在 /data/qia/TopoScaleEEG 运行。cellpose 中使用 experiments/mi/lib 和已有 raw、mi.npz。依次执行 bash motor_imagery/topo/run.sh、bash motor_imagery/topo/reconstruct.sh、bash motor_imagery/topo/down.sh、bash motor_imagery/topo/report.sh。复现实验请使用全新结果目录，避免复用 down.sh 读取的 *.val.json。结果在 experiments/mi/topo_v1。原权重与上一轮分类保留。

使用 MNE standard_1020 模板头坐标（米），按预训练的 64 个通道名称匹配，非个体实测。三组均从第 46 轮权重开始，仅用运动域。off 关闭坐标，on 输入标准坐标，shuffle 每个种子固定打乱映射。种子 2026、2027、2028。原权重缺少解码头，冻结编码器拟合 300 步线性重建头并在组间复制。每组 12 轮，每轮 50 步，批量 8，编码器和重建头的 AdamW 学习率分别为 3e-5 和 3e-4。使用相同的宽频 4 秒窗、每通道 50% 连续掩码、波形 L1 加 0.1 倍对数功率谱 L1。68 人训练、8 人固定验证，每人 32 窗，按损失最小选择。各组 pt 的 coords 必须在推理时传入编码器，不能只加载 state_dict。

为消除重建头训练量差异，另冻结各组编码器，统一用 68 人每人 12 窗拟合岭回归重建头，在独立的下游验证 16 人每人 32 窗评估。该 MAE 与仓库原日志使用不同样本及解码头，不直接比较。另在原下游划分 76/16/17 人上测左右运动区特征冻结探针（按各自原生坐标输入，训练集标准化，岭系数 100）和完全相同的 MI-06 微调（全部使用标准坐标，超参同上一轮）。验证平衡准确率选轮，最后测试。原权重的冻结探针是确定性的。仅比较本次配对结果。
