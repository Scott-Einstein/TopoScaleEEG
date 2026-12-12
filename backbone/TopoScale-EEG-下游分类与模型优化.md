是的，你理解得完全正确。**目前的 `model.py` 只实现了脑电特征提取编码器（Encoder），尚未实现任何分类任务。**

你负责的是整个研究的共享骨干网络（Backbone）及其自监督预训练。后面的同学需要在这个骨干网络的基础上，分别构建适合自己任务的分类模型，并通过有监督训练提升性能。

我建议你们第一轮实验保留现有 Encoder 的结构，各自在外部增加任务专属模块。后续再根据实验结果决定是否改进骨干网络。

---

# 一、目前你的模型究竟实现了什么？

根据之前编写的 `model.py`，目前的模型架构为：

```text
             原始 EEG 信号
                   ↓
          数据预处理与归一化
                   ↓
       ┌───────────┴───────────┐
       ↓                       ↓
  Local Branch           Context Branch
  局部特征提取              上下文特征提取
    0.5 秒                     1 秒
       ↓                       ↓
       └───────────┬───────────┘
                   ↓
              多尺度特征融合
                   ↓
              时间位置编码
                   ↓
       ┌───────────────────────┐
       │   Temporal Attention  │
       │       时间注意力       │
       │           ↓           │
       │   Spatial Attention   │ × 4
       │       空间注意力       │
       │           ↓           │
       │          FFN          │
       └───────────────────────┘
                   ↓
               LayerNorm
                   ↓
              EEG 特征向量
```

你当前的模型执行下面的代码：

```python
encoder = Encoder()
features = encoder(x)
```

得到的是一组高维脑电特征。

| 输入数据 | 输入形状 | 编码器输出形状 |
|---|---|---|
| 运动想象，2 秒 | `[B, 64, 200]` | `[B, 64, 4, 128]` |
| 运动想象，4 秒 | `[B, 64, 400]` | `[B, 64, 8, 128]` |
| 睡眠分期，30 秒 | `[B, 2, 3000]` | `[B, 2, 60, 128]` |

其中各个维度分别代表批次大小、通道数量、时间片数量和特征维度。

你训练时使用的重建头是在 `train.py` 中单独定义的。

```python
head = nn.Linear(128, 50)
```

它负责将每个 128 维特征还原为 50 个脑电采样点。保存 `best_encoder.pt` 时，仅保存了编码器及其相关配置信息。

因此，下游同学需要自行添加分类头。

---

# 二、整个团队最终应该构建怎样的模型？

```text
                 TopoScale-EEG
                共享预训练编码器
                best_encoder.pt
                       │
          ┌────────────┴────────────┐
          ↓                         ↓
    运动想象任务                  睡眠分期任务
     MI Head                     Sleep Head
          ↓                         ↓
    空间特征聚合                  时间特征聚合
          ↓                         ↓
    左右半球特征建模              睡眠时序建模
          ↓                         ↓
       分类层                       分类层
          ↓                         ↓
       2 个类别                    5 个类别
          ↓                         ↓
      左手 / 右手              W / N1 / N2 / N3 / REM
          ↓
    OpenBMI 外部验证
```

两个任务使用同一份预训练权重作为初始化，随后各自独立微调。微调完成后，会得到两个不同的下游模型。

| 模型文件 | 用途 | 负责人 |
|---|---|---|
| `best_encoder.pt` | 共享预训练编码器 | 你 |
| `best_mi_model.pt` | 左右手运动想象分类 | 运动想象负责人 |
| `best_sleep_model.pt` | 睡眠五分类 | 睡眠分期负责人 |

---

# 三、负责运动想象的同学应该怎么做？

## 1. 首先构建基础分类模型

建议新增一个 `mi_model.py`，直接导入你的 Encoder。

```python
import torch
import torch.nn as nn
from model import Encoder


class MIClassifier(nn.Module):
    def __init__(self, pretrained_path=None):
        super().__init__()

        if pretrained_path is not None:
            ckpt = torch.load(
                pretrained_path,
                map_location='cpu',
                weights_only=True
            )
            self.encoder = Encoder(**ckpt['model_args'])
            self.encoder.load_state_dict(ckpt['encoder'])
        else:
            self.encoder = Encoder()

        self.classifier = nn.Sequential(
            nn.LayerNorm(128),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        # x: [B, 64, 200]，已归一化
        features = self.encoder(x)

        # [B, 64, 4, 128] -> [B, 128]
        features = features.mean(dim=(1, 2))

        return self.classifier(features)
```

使用方式：

```python
model = MIClassifier('best_encoder.pt')

x = torch.randn(8, 64, 200)
y = model(x)

print(y.shape)
```

输出为：

```text
torch.Size([8, 2])
```

这两个输出分别对应左右手的分类得分，可以使用交叉熵损失进行训练。

```python
criterion = nn.CrossEntropyLoss()
loss = criterion(y, labels)
```

这个版本适合作为最基础的分类对照模型。

## 2. 如何进一步提高运动想象分类性能？

这里有一个与你当前模型架构密切相关的问题。

**当前预训练没有启用电极坐标，而且编码器没有显式的通道身份编码。如果直接对所有通道求平均，模型会失去区分左右电极位置的能力。**

例如，把输入中的 C3 和 C4 通道交换，在未使用坐标的情况下，上面的全局平均池化模型会产生相同的分类输出。

而左右手运动想象恰恰需要关注左右半球之间的差异。因此，运动想象负责人有非常明确的模型改进方向。

### 改进方向 A：保留空间通道信息

只对时间维度进行平均，保留 64 个通道各自的特征。

```python
self.classifier = nn.Sequential(
    nn.Linear(64 * 128, 256),
    nn.GELU(),
    nn.Dropout(0.5),
    nn.Linear(256, 2)
)
```

```python
def forward(self, x):
    features = self.encoder(x)
    features = features.mean(dim=2)
    features = features.flatten(1)
    return self.classifier(features)
```

这样分类器可以学习不同电极的重要性。缺点是参数量增加，而且固定了通道数量和顺序，后续 OpenBMI 验证需要统一通道布局。

### 改进方向 B：左右半球差异建模

这是我更推荐运动想象负责人尝试的方向。

```text
          Encoder 输出特征
                 ↓
       ┌─────────┴─────────┐
       ↓                   ↓
   左半球特征            右半球特征
   C3、FC3、CP3         C4、FC4、CP4
       ↓                   ↓
       └─────────┬─────────┘
                 ↓
          左右半球特征相减
                 ↓
       拼接左侧、右侧、差异特征
                 ↓
              二分类
```

核心实现可以写为：

```python
features = self.encoder(x)

left = features[:, self.left_indices].mean(dim=(1, 2))
right = features[:, self.right_indices].mean(dim=(1, 2))

diff = left - right

combined = torch.cat([left, right, diff], dim=-1)

logits = self.classifier(combined)
```

分类头相应修改为：

```python
self.classifier = nn.Sequential(
    nn.LayerNorm(128 * 3),
    nn.Linear(128 * 3, 128),
    nn.GELU(),
    nn.Dropout(0.3),
    nn.Linear(128, 2)
)
```

其中 `left_indices` 和 `right_indices` 需要根据实际输入的电极名称生成。EEGMMIDB 和 OpenBMI 应分别根据各自的通道顺序进行映射。

### 改进方向 C：启用电极空间坐标

你的 `model.py` 中已经预留了这个接口。

```python
features = self.encoder(x, coords=coords)
```

模型内部也已经存在：

```python
self.xyz = nn.Linear(3, dim, bias=False)
```

以及：

```python
self.distance_weight
```

这两个模块可以引入电极位置及电极之间的距离信息。

由于本次预训练没有传入 `coords`，这些几何参数尚未通过预训练学习。启用后需要在下游训练时更新它们，并保证两个数据集坐标系一致。

这一方向也可以作为你们 TopoScale-EEG 中拓扑建模部分的消融实验。

---

# 四、负责睡眠分期的同学应该怎么做？

睡眠分期负责人同样可以导入你的 Encoder，但重点应该放在时间信息的利用上。

## 1. 基础睡眠分类模型

新增 `sleep_model.py`。

```python
import torch
import torch.nn as nn
from model import Encoder


class SleepClassifier(nn.Module):
    def __init__(self, pretrained_path=None):
        super().__init__()

        if pretrained_path is not None:
            ckpt = torch.load(
                pretrained_path,
                map_location='cpu',
                weights_only=True
            )
            self.encoder = Encoder(**ckpt['model_args'])
            self.encoder.load_state_dict(ckpt['encoder'])
        else:
            self.encoder = Encoder()

        self.classifier = nn.Sequential(
            nn.LayerNorm(128),
            nn.Dropout(0.3),
            nn.Linear(128, 5)
        )

    def forward(self, x):
        # x: [B, 2, 3000]，已归一化
        features = self.encoder(x)

        # [B, 2, 60, 128] -> [B, 128]
        features = features.mean(dim=(1, 2))

        return self.classifier(features)
```

输入一个 30 秒的睡眠窗口，输出 5 个类别的得分。

```python
model = SleepClassifier('best_encoder.pt')

x = torch.randn(8, 2, 3000)
y = model(x)

print(y.shape)
```

```text
torch.Size([8, 5])
```

## 2. 如何进一步提高睡眠分期性能？

### 改进方向 A：时间注意力池化

原本的平均池化将 60 个时间片赋予相同的权重，可以改成让模型自动学习哪些时间片更重要。

```python
self.attention = nn.Sequential(
    nn.Linear(128, 64),
    nn.Tanh(),
    nn.Linear(64, 1)
)
```

```python
def forward(self, x):
    features = self.encoder(x)

    # [B, 2, 60, 128] -> [B, 60, 128]
    features = features.mean(dim=1)

    weights = torch.softmax(
        self.attention(features), dim=1
    )

    features = (features * weights).sum(dim=1)

    return self.classifier(features)
```

这个改进增加的参数量较少，适合作为第一项结构优化。

### 改进方向 B：增加 BiGRU 或 BiLSTM

```text
       30秒睡眠脑电
              ↓
       预训练 Encoder
              ↓
       60个时间片特征
              ↓
            BiGRU
              ↓
       Attention Pooling
              ↓
            五分类
```

例如：

```python
self.gru = nn.GRU(
    input_size=128,
    hidden_size=64,
    num_layers=1,
    batch_first=True,
    bidirectional=True
)
```

```python
features = self.encoder(x)
features = features.mean(dim=1)
features, _ = self.gru(features)
```

你的 Encoder 本身已经包含时间注意力机制，因此额外加入 GRU 是否值得，需要与基础模型进行实验对照。

### 改进方向 C：连续睡眠窗口建模

这是我更推荐睡眠负责人深入研究的方向。

```text
前60秒    前30秒    当前30秒    后30秒    后60秒
   ↓         ↓         ↓          ↓         ↓
 Encoder   Encoder   Encoder    Encoder   Encoder
   ↓         ↓         ↓          ↓         ↓
   └─────────┴─────────┴──────────┴─────────┘
                       ↓
                时序上下文模块
                BiGRU / Transformer
                       ↓
               当前窗口睡眠阶段
```

一次输入连续的 5 个睡眠窗口，共 150 秒，利用相邻窗口辅助判断中间窗口的睡眠阶段。

构造样本时需要限制在同一被试、同一晚及连续有效标注范围内。使用未来窗口的版本适用于离线分期。

---

# 五、除了修改网络结构，组员还能如何提升性能？

这是下游实验中非常重要的一部分。

## 1. 冻结编码器训练分类头（Linear Probing）

```python
for param in model.encoder.parameters():
    param.requires_grad = False
```

```text
Encoder       冻结
Classifier    训练
```

严格的线性探测应使用固定的特征聚合方式和单层线性分类器。

这一组实验可以衡量预训练编码器提取的特征本身具有多强的分类能力。

## 2. 部分微调（Partial Fine-tuning）

你的 Encoder 一共有 4 个 Transformer Block，可以先冻结前两个，只训练后两个及输出归一化层。

```python
for param in model.encoder.parameters():
    param.requires_grad = False

for block in model.encoder.blocks[-2:]:
    for param in block.parameters():
        param.requires_grad = True

for param in model.encoder.output.parameters():
    param.requires_grad = True
```

```text
Local Branch        冻结
Context Branch      冻结
Block 1             冻结
Block 2             冻结
Block 3             训练
Block 4             训练
LayerNorm           训练
Classifier          训练
```

## 3. 全参数微调（Full Fine-tuning）

```python
for param in model.parameters():
    param.requires_grad = True
```

建议尝试给预训练编码器和新建的分类模块设置不同学习率。

```python
encoder_params = list(model.encoder.parameters())
encoder_ids = {id(p) for p in encoder_params}

head_params = [
    p for p in model.parameters()
    if id(p) not in encoder_ids
]

optimizer = torch.optim.AdamW(
    [
        {
            'params': encoder_params,
            'lr': 1e-5
        },
        {
            'params': head_params,
            'lr': 1e-3
        }
    ],
    weight_decay=1e-2
)
```

这里的学习率是建议的实验起点，具体取值通过验证集选择。

## 4. 数据处理与训练策略优化

| 优化方式 | 运动想象 | 睡眠分期 |
|---|---|---|
| 学习率调整 | 可以尝试 | 可以尝试 |
| 分类头 Dropout | 可以尝试 | 可以尝试 |
| 时间窗口选择 | 重点优化 | 按 30 秒标签对齐 |
| 通道选择 | 重点优化 | 比较单导联与双导联 |
| 类别加权损失 | 根据类别分布决定 | 重点尝试 |
| 时间平移增强 | 保持任务标签有效 | 保持分期标签有效 |
| 频带选择 | 可以尝试 | 可以尝试 |
| 连续窗口建模 | 可选 | 重点优化 |
| 空间位置建模 | 重点优化 | 需适配双极导联 |

---

# 六、后面的同学具体需要完成哪些实验？

如果我是这个项目的负责人，我会要求两位下游任务同学按照以下顺序开展实验。

## 运动想象负责人

| 实验编号 | 编码器 | 分类模块 | 实验目的 |
|---|---|---|---|
| MI-01 | 随机初始化 | 基础分类头 | 建立基准 |
| MI-02 | 联合预训练，冻结 | 线性分类头 | 评估预训练特征 |
| MI-03 | 联合预训练，全量微调 | 基础分类头 | 验证预训练收益 |
| MI-04 | 联合预训练 | 保留通道的分类头 | 验证空间信息作用 |
| MI-05 | 联合预训练 | 左右半球差异模块 | 验证任务专属结构 |
| MI-06 | 联合预训练 | 电极坐标建模 | 验证拓扑信息作用 |
| MI-07 | 最优运动模型 | OpenBMI 外部验证 | 评估跨数据集泛化 |

## 睡眠分期负责人

| 实验编号 | 编码器 | 分类模块 | 实验目的 |
|---|---|---|---|
| SL-01 | 随机初始化 | 基础分类头 | 建立基准 |
| SL-02 | 联合预训练，冻结 | 线性分类头 | 评估预训练特征 |
| SL-03 | 联合预训练，全量微调 | 基础分类头 | 验证预训练收益 |
| SL-04 | 联合预训练 | 时间注意力池化 | 验证重要时间片作用 |
| SL-05 | 联合预训练 | BiGRU | 验证时序建模作用 |
| SL-06 | 联合预训练 | 连续多窗口建模 | 验证上下文信息作用 |
| SL-07 | 最优睡眠模型 | 类别加权损失 | 改善少数类别表现 |

为了区分分类头改进与预训练带来的收益，最后选出的最佳分类结构还应补做一次随机初始化对照。所有模型选择均使用验证集，测试集留到最终评估。

---

# 七、你的代码和其他同学的代码应该如何组织？

建议你们统一使用下面的项目结构。

```text
TopoScale-EEG/
│
├── backbone/
│   ├── model.py                # 你负责的共享编码器
│   └── best_encoder.pt         # Epoch 46 预训练权重
│
├── pretrain/
│   ├── train.py                # 自监督预训练
│   ├── eeg_data.py
│   └── verify.py
│
├── motor_imagery/
│   ├── mi_dataset.py           # 运动想象标签与数据处理
│   ├── mi_model.py             # 运动分类模型
│   ├── mi_train.py             # 训练与微调
│   └── mi_evaluate.py          # 分类性能评估
│
├── sleep_staging/
│   ├── sleep_dataset.py        # 睡眠标签与数据处理
│   ├── sleep_model.py          # 睡眠分类模型
│   ├── sleep_train.py
│   └── sleep_evaluate.py
│
├── external_validation/
│   ├── openbmi_dataset.py
│   └── openbmi_evaluate.py
│
└── splits/
    ├── motor_split.csv
    └── sleep_split.csv
```

所有人共用同一份 `model.py`，各自维护自己的任务模型和训练脚本。

上面的分类代码是结构示例，输入需要先按预训练权重中 `domains` 保存的通道顺序及对应数据集的中位数、IQR 进行归一化。代码片段尚未在你们的真实数据上运行验证。

---

# 八、你自己还需要继续修改模型结构吗？

我认为你目前可以把主要精力转向预训练部分的消融实验，这也更符合你负责共享骨干网络的分工。

| 实验 | 修改内容 | 研究目的 |
|---|---|---|
| 预训练实验一 | 仅 EEGMMIDB | 验证单数据集预训练效果 |
| 预训练实验二 | 仅 Sleep-EDF | 验证睡眠预训练效果 |
| 预训练实验三 | 两个数据集联合预训练 | 验证跨任务联合学习效果 |
| 结构消融一 | 去掉 Context Branch | 验证多尺度建模作用 |
| 结构消融二 | 去掉空间注意力 | 验证空间建模作用 |
| 损失消融 | 去掉频谱损失 | 验证频谱重建作用 |
| 遮挡消融 | 比较 25%、50%、75% | 验证遮挡策略作用 |

这些实验需要统一数据划分、训练预算与评价流程，再通过下游分类结果比较不同预训练方案。你之前的运动单独预训练与这次联合预训练存在训练预算和验证设置差异，需要统一条件后再用于正式论文对照。

**另外，我需要修正上一轮结果分析中的一个结论。** 目前第 46 轮取得的运动脑电 35.30% 和睡眠脑电 4.95% 改善率，证明了模型在两个数据集上的重建能力。跨任务迁移能力仍需要通过上述分类对照实验来证明。

---

**简单来说，你负责让模型学会如何提取脑电特征，运动想象同学负责让这些特征能够区分左右手，睡眠分期同学负责让这些特征能够区分不同睡眠阶段。**

他们完全可以在共享编码器的基础上设计自己的创新模块。第一版保留你的 Encoder，重点改进各自的分类头、特征聚合方式和微调策略，这样既能保证团队研究的一致性，也能让每个人拥有独立的研究内容。
