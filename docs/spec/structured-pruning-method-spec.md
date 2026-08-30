# ResNet-50 检测模型结构化剪枝方法 Spec

> 2026-08-30 兼容性补充：本文下面的 `2048×13×13 → 5` 检测头及旧脚本描述属于历史
> `resnet50_simplegrid`。新的 V2 是 `resnet50_ssd`，使用 layer2/3/4 三尺度 SSD MultiBox，
> 见 [新检测头 Spec](classic-ssd-head-spec.md)。本文的残差安全原则仍适用，但现有剪枝脚本
> **尚未适配 SSD 三个分类/回归分支**，不得直接处理新 checkpoint，也不能复用旧剪枝/AP/延迟结果。

> 状态：第一版实验与实现基线  
> 适用目录：`vgg-19/`  
> 适用任务：UA-DETRAC 单类别车辆检测  
> 方法定位：ALDPM 离线候选模型仓库的构建方法，不单独声明为全新的剪枝理论  
> 基础模型事实：当前 `vgg-19/detector.py` 实际使用 ResNet-50 backbone，而非 VGG-19

## 1. 文档目的

本文档规定后续重新开展剪枝实验时使用的模型边界、剪枝位置、重要性准则、迭代过程、精度恢复策略、对比实验和验收标准。

本次工作的目标不是继续调整现有的“指定 `conv3` 层并统一删除固定比例通道”方案，而是建立一套：

1. 不破坏 ResNet 残差通道语义；
2. 能够产生真实稠密小模型并获得设备侧加速；
3. 根据检测任务损失决定通道重要性；
4. 在相同 FLOPs 预算下公平比较多种重要性方法；
5. 通过迭代剪枝、BN 重校准和知识蒸馏降低精度损失；
6. 可以重复生成 ALDPM 在线调度所需候选模型仓库。

## 2. 当前实现的问题基线

当前 `vgg-19/model_prunes.py` 的主要流程为：加载基础权重，按照卷积核 L1 范数选择通道，对指定层一次性物理剪枝，然后立即评估。

已确认的主要风险如下：

- 实验主要剪除 ResNet bottleneck 的 `conv3` 输出通道；该输出直接参与残差相加，不同 block 独立选择通道会破坏相加两侧的通道对应关系。
- 多个 stage 使用相同剪枝率，没有根据层敏感度或实际 FLOPs 收益分配预算。
- 30% 至 70% 的通道被一次性删除，结构扰动过大。
- 剪枝后没有 BN 统计量重校准，也没有恢复训练或知识蒸馏。
- `train.py` 总是实例化原始宽度模型，不能直接加载物理剪枝后的可变结构 `state_dict`。
- 当前快速评估使用随机序列、固定置信度阈值和非标准 AP 积分，不适合作为正式论文结果。
- 当前实验以通道比例为控制量；不同剪法得到的 FLOPs 不相等，不能形成公平的方法对比。

因此，现有结果只用于说明旧方案存在问题，不作为新剪枝方法的有效对照结果。旧方案必须在修复后的统一评估器中重新运行。

## 3. 方法总览

推荐主方法命名为：

**依赖感知、FLOPs 约束的一阶 Taylor 迭代通道剪枝与知识蒸馏**。

英文工作名称：

**Dependency-aware Iterative Taylor Channel Pruning with Knowledge Distillation**。

完整流程如下：

```text
训练并冻结完整基础模型，作为 teacher
              ↓
在固定 calibration split 上累计通道 Taylor 重要性
              ↓
构建包含 Conv、BN、残差连接和下游输入的剪枝依赖组
              ↓
按“重要性 / 可节省 FLOPs”全局排序
              ↓
删除本轮约占原模型 5% FLOPs 的低分通道
              ↓
执行 BN 统计量重校准和 2～3 epoch 短恢复
              ↓
重新计算重要性并继续剪枝，直到达到目标 FLOPs
              ↓
使用 teacher 对最终 student 蒸馏微调
              ↓
在固定 test split 和目标 Jetson 上测量精度与真实性能
```

该方法最终输出规则稠密的较小卷积网络，不以掩码置零产生的理论稀疏率代替真实性能收益。

## 4. 模型与剪枝边界

### 4.1 基础结构

当前检测模型由以下两部分构成：

- ResNet-50 backbone：输出 `2048 × 13 × 13` 特征；
- 检测头：`Conv(2048, 256, 3×3) → BN → ReLU → Conv(256, 5, 1×1)`。

ResNet-50 bottleneck 的结构为：

```text
input ───────────────────────────────────────┐
  │                                          │
conv1 → bn1 → relu → conv2 → bn2 → relu     │
  → conv3 → bn3 ─────────────────────────── add → relu
                                             │
                         optional downsample ┘
```

### 4.2 默认可剪位置

主方法只从以下位置建立候选通道组：

1. `backbone.layer1..layer4.*.conv1` 的输出通道：
   - 同步删除对应 `bn1` 通道；
   - 同步删除相同 block 中 `conv2` 的输入通道。
2. `backbone.layer1..layer4.*.conv2` 的输出通道：
   - 同步删除对应 `bn2` 通道；
   - 同步删除相同 block 中 `conv3` 的输入通道。
3. `detection_head.0` 的输出通道：
   - 同步删除 `detection_head.1` 的对应 BN 通道；
   - 同步删除 `detection_head.3` 的输入通道。

剪枝后 bottleneck 的外部输入和输出宽度保持不变，残差 identity 与主分支输出仍保持原有通道定义。

### 4.3 默认禁止剪枝位置

除专门消融实验外，不剪以下结构：

- backbone 最初的 `conv1` 和 `bn1`；
- 每个 bottleneck 的 `conv3` 输出和 `bn3`；
- shortcut/downsample 的输出通道；
- detection head 最终的 5 个输出通道；
- 所有直接决定 `13 × 13 × 5` 输出格式的维度。

禁止将“所有 block 的 `conv3` 使用相同比例”视为已经解决残差依赖。相同比例只保证宽度相同，不保证被压缩后的通道语义一致。

### 4.4 通道数硬约束

- 每个可剪卷积至少保留 16 个通道；
- 输出通道数优先对齐为 8 的倍数；
- 单个模块默认最多删除原始通道的 40%；
- 任一依赖组在修改前后都必须通过一次形状检查和完整前向传播；
- 实现不得丢失原模块的 stride、padding、dilation、groups、bias、dtype、device、BN eps、BN momentum 和运行统计配置。

## 5. 通道重要性与 FLOPs 预算

### 5.1 主方法：一阶 Taylor 重要性

在固定 calibration split 上，对通道激活 `A_c` 及其损失梯度累计：

```text
I_c = mean(|A_c * dL/dA_c|)
```

其中 `L` 必须是检测任务的真实训练损失，而不是 ImageNet 分类损失。分数至少在多个 batch 上累计，再进行层内或依赖组内归一化，禁止仅根据一个 batch 决策。

如果一个通道的删除会联动多个参数，则依赖组重要性为所有联动成员贡献的聚合值。具体聚合方式必须写入实验配置，主实验默认使用组内求和后按组大小归一化。

### 5.2 FLOPs 感知排序

主方法使用以下性价比分数进行全局排序：

```text
score_c = normalized_importance_c / saved_FLOPs_c
```

分数越低，表示该通道对损失影响较小且能够节省较多计算，应优先删除。

最终压缩强度以总模型 FLOPs 降低比例定义，不以各层统一通道删除比例定义。参数量、文件大小和稀疏率只作为伴随指标。

### 5.3 层级上限

为避免全局排序过度集中到少数敏感层，默认设置以下候选上限：

| 区域 | 默认最大通道剪枝率 | 说明 |
|---|---:|---|
| layer1 内部宽度 | 10% | 保留浅层纹理与小目标信息 |
| layer2 内部宽度 | 20% | 较保守地获取高分辨率 FLOPs 收益 |
| layer3 内部宽度 | 40% | 主要计算压缩区域 |
| layer4 内部宽度 | 40% | 主要参数压缩区域 |
| detection head 中间宽度 | 30% | 靠近任务输出，限制激进剪枝 |

以上为安全上限，不是固定剪枝比例。正式实验可通过敏感度扫描修改，但修改必须只依据 validation split。

## 6. 依赖处理要求

实现必须使用可验证的依赖图或等价的显式依赖组机制。推荐采用 Torch-Pruning/DepGraph；如果自行实现，必须达到相同的依赖一致性要求。

每次执行物理剪枝前必须：

1. 从示例输入构建计算图；
2. 找到目标通道涉及的所有 Conv、BN 和下游输入切片；
3. 检查该依赖组是否触及禁止剪枝位置；
4. 模拟计算剪枝后的通道数和 FLOPs；
5. 完成物理删除后运行完整前向传播；
6. 记录修改前后每个模块的形状。

禁止继续用硬编码的“寻找下一 bottleneck”逻辑作为正式主方法，因为该逻辑难以覆盖残差、downsample、检测头以及未来可能出现的网络结构变化。

## 7. 迭代剪枝过程

### 7.1 剪枝步长

- 每轮目标：删除约占原始模型 5% 的 FLOPs；
- 允许误差：单轮实际值与目标值相差不超过 1 个百分点；
- 每轮结束后重新计算 Taylor 分数；
- 不复用第一轮分数完成全部剪枝；
- 最后一轮只删除达到最终预算所需的部分通道。

### 7.2 BN 重校准

每轮物理剪枝后，先冻结参数，只更新 BN running mean 和 running variance：

- 使用 training split 的固定无增强 calibration loader；
- 默认运行 500～2000 个 batch，具体数量写入配置；
- 不反向传播，不更新卷积权重；
- 重校准后立即在 validation split 测量一次恢复前 mAP。

### 7.3 短恢复训练

每轮剪枝后执行 2～3 epoch 短恢复：

- 使用基础模型训练时相同的数据预处理和检测损失；
- 学习率使用完整微调初始学习率的约 0.1～0.3 倍；
- 使用 warm-up 和 cosine decay；
- 保存该轮剪枝前、BN 重校准后和短恢复后的指标；
- 若恢复后 validation mAP 相对上一轮下降超过预设阈值，则停止继续剪枝。

默认停止阈值为单轮绝对 mAP@0.5 下降超过 2 个百分点。最终阈值需在第一阶段实验后锁定。

## 8. 最终知识蒸馏微调

### 8.1 Teacher 与 student

- teacher：剪枝前、在 validation split 上表现最好的完整模型；
- student：达到目标 FLOPs 后的物理剪枝模型；
- teacher 全程冻结并保持 eval 模式；
- student 使用 training split 训练，并只用 validation split 选择 checkpoint。

### 8.2 蒸馏损失

主实验使用：

```text
L_total = L_det + lambda_out * L_output_kd + lambda_feat * L_feature_kd
```

初始建议：

- `lambda_out = 0.5`；
- `lambda_feat = 0.1`。

`L_output_kd` 包含：

- teacher/student objectness logits 的软目标损失；
- teacher 高置信度网格及真实正样本网格上的中心坐标和宽高回归损失。

`L_feature_kd` 包含：

- layer2、layer3、layer4 输出特征的归一化 MSE；
- 必要时对 teacher 特征执行 stop-gradient；
- 因主方法保留 stage 外部宽度，默认不需要额外通道适配器。

蒸馏微调建议运行 30～50 epoch。确切 epoch、学习率、warm-up、权重衰减和蒸馏温度必须通过 validation split 确定，并对所有同预算对比方法使用相同调参预算。

## 9. 对比方法

所有方法必须在相同基础权重、数据划分、目标 FLOPs、训练 epoch 和评估器下运行。

### 9.1 必需对比

1. **Unpruned baseline**：不剪枝的完整模型。
2. **Legacy L1-conv3**：当前手工 `conv3` L1 剪枝方法，经统一评估器重新运行。
3. **Group L1**：依赖感知的卷积组 L1/L2 范数剪枝。
4. **FPGM**：根据滤波器对几何中值的冗余程度剪枝。
5. **BN Slimming**：对 BN scaling factor 加稀疏正则，训练后物理删除低权重通道。
6. **Taylor（主方法）**：任务损失驱动的一阶 Taylor 依赖组剪枝。

### 9.2 公平性要求

- 主比较使用相同目标 FLOPs，而不是相同通道比例；
- 对所有需要恢复训练的方法提供相同最大 epoch；
- 所有方法使用相同 teacher 做可选 KD 对照；
- BN Slimming 额外稀疏训练成本必须单独报告；
- 不允许只给主方法蒸馏而不给基线等价训练预算；
- 旧方法如果发生结构错误或不能前向传播，应报告失败原因，不能静默跳过。

## 10. 正式实验矩阵

### 10.1 方法对比

固定目标为 FLOPs 降低 30%：

| ID | 方法 | 依赖感知 | 迭代剪枝 | 恢复策略 |
|---|---|---|---|---|
| B0 | Unpruned | — | — | 原始训练 |
| B1 | Legacy L1-conv3 | 否/手工 | 否 | 等预算普通微调 |
| B2 | Group L1 | 是 | 是 | 普通微调 |
| B3 | FPGM | 是 | 是 | 普通微调 |
| B4 | BN Slimming | 是 | 训练感知 | 普通微调 |
| M0 | Taylor | 是 | 是 | 普通微调 |
| M1 | Taylor（Ours） | 是 | 是 | 输出与特征蒸馏 |

### 10.2 压缩率曲线

主方法分别生成：

| ID | 目标 FLOPs 降低 |
|---|---:|
| T20 | 20% |
| T30 | 30% |
| T40 | 40% |
| T50 | 50% |

优先完成 T20、T30 和 T40。只有 T40 仍保持可用精度时才将 T50 作为主表候选，否则 T50 仅作为极限压缩分析。

### 10.3 消融实验

固定为与 T30 相同的目标 FLOPs：

| ID | 变更 | 验证问题 |
|---|---|---|
| A1 | 一次性剪到 30% | 迭代剪枝是否必要 |
| A2 | 迭代剪枝但不做 KD | 蒸馏是否恢复精度 |
| A3 | 不使用 FLOPs 感知分数 | FLOPs 约束排序是否有效 |
| A4 | 所有可剪层统一通道率 | 自适应层预算是否有效 |
| A5 | 只做输出蒸馏 | 特征蒸馏是否有效 |
| A6 | 完整方法 | 最终对照 |

### 10.4 重复次数

- B0、B2、B3、B4、M0、M1 和所有压缩率主结果至少运行 3 个随机种子；
- 报告均值与标准差；
- Legacy 方法如果成本允许也运行 3 次，否则明确标为确定性单次结果；
- 所有 seed、数据划分哈希和配置文件必须随结果保存。

## 11. 数据划分与评估协议

### 11.1 数据划分

必须按视频 sequence 划分，禁止按帧随机划分，以避免相邻帧泄漏：

- training split：基础训练、剪枝校准、恢复训练和蒸馏；
- validation split：敏感度上限、学习率、停止条件和 checkpoint 选择；
- test split：所有设计和超参数锁定后只做最终评估。

候选模型不得使用 test annotations 进行 epoch 选择或剪枝停止决策。

### 11.2 检测指标

正式结果至少记录：

- AP/mAP@0.5；
- AP/mAP@0.5:0.95；
- Precision；
- Recall；
- PR 曲线；
- 剪枝前、刚剪枝后、BN 重校准后和最终微调后的精度。

评估器必须：

- 使用固定 sequence 列表；
- 使用标准 precision envelope/AP 积分；
- 在需要时使用固定 NMS 配置；
- 使用足够低的置信度阈值生成完整 PR 曲线；
- 将 IoU、confidence、NMS 和 AP 版本写入结果元数据；
- 对所有模型使用完全相同的后处理。

### 11.3 复杂度与部署指标

每个模型至少记录：

- 参数量；
- MACs 与 FLOPs，并声明二者换算规则；
- 权重文件大小；
- batch=1 延迟的 mean、median、P95；
- FPS；
- 峰值 GPU/统一内存；
- 目标 Jetson 型号、功耗模式、软件版本和精度模式。

真实性能测量必须包含预热、设备同步和重复运行。理论 FLOPs 降低不能替代 Jetson 上的真实延迟结果。

## 12. 训练与检测基线前置条件

剪枝实验开始前，必须先锁定一个可信基础模型：

1. 修复并统一训练、验证和测试划分；
2. 固定随机种子和数据增强；
3. 确认基础模型已充分收敛，不能默认以当前 10 epoch、`1e-5` 学习率作为最终训练设置；
4. 将置信度损失改为数值稳定的 logits 形式或证明现实现无异常；
5. 检查空目标 batch 是否会令 box/wh MSE 产生 NaN；
6. 记录同一网格中多个车辆被覆盖的比例。

当前检测头每个网格只能表达一个框，数据集代码在同一网格出现多个目标时会保留最后一个。该限制可能约束绝对 mAP。剪枝论文结果必须把“基础检测器能力不足”和“剪枝造成的相对损失”区分开，不得把二者混为剪枝效果。

## 13. 配置与产物规范

每次实验应使用独立 YAML 或 JSON 配置，至少包含：

```yaml
experiment_id: M1_T30_seed42
base_checkpoint: path/to/base.pth
teacher_checkpoint: path/to/base.pth
seed: 42
target_flops_reduction: 0.30
step_flops_reduction: 0.05
importance: taylor_activation_gradient
dependency_mode: depgraph
channel_round_to: 8
min_channels: 16
layer_caps:
  layer1: 0.10
  layer2: 0.20
  layer3: 0.40
  layer4: 0.40
  detection_head: 0.30
bn_recalibration_batches: 1000
recovery_epochs_per_step: 3
final_finetune_epochs: 40
knowledge_distillation:
  enabled: true
  lambda_output: 0.5
  lambda_feature: 0.1
```

每个候选模型目录至少包含：

```text
candidate_dir/
├── config.yaml
├── model_spec.json
├── weights.pth
├── pruning_history.jsonl
├── metrics_validation.json
├── metrics_test.json
├── complexity.json
├── latency_jetson.json
├── environment.json
└── logs/
```

`model_spec.json` 必须能够重新实例化物理剪枝结构，至少记录所有可变卷积层的输入/输出通道以及基础模型版本。禁止只保存无法由当前构造函数恢复的裸 `state_dict`。

## 14. 实现模块建议

后续实现建议拆分为以下模块，避免继续扩充单个 `model_prunes.py`：

```text
vgg-19/pruning/
├── config.py             # 配置解析与校验
├── dependency.py         # 依赖图和可剪组发现
├── importance.py         # L1、FPGM、BN、Taylor 评分
├── budget.py             # FLOPs 预算和层级上限
├── pruner.py             # 迭代物理剪枝
├── recalibrate_bn.py     # BN 重校准
├── distillation.py       # teacher/student 蒸馏损失
├── model_io.py           # 可变结构模型保存与恢复
├── evaluator.py          # 统一精度和复杂度评估
├── benchmark_jetson.py   # 设备侧延迟与内存测量
└── run_experiment.py     # 单实验入口
```

旧的 `model_prunes.py` 保留为 legacy baseline，除必要 bug 修复外不再承载新主方法。

## 15. 验收标准

### 15.1 正确性

- 任意剪枝轮次后都能完成 `1 × 3 × 416 × 416` 前向和反向传播；
- 输出始终为 `1 × 13 × 13 × 5`；
- 所有残差相加两侧 shape 一致，外部通道定义未被错误重排；
- 剪枝模型保存后可在新进程中独立恢复；
- 恢复模型输出与保存前输出在容差范围内一致；
- 实际参数量和 FLOPs 随剪枝轮次单调下降；
- 禁止剪枝层保持原始形状。

### 15.2 实验完整性

- 完成 B0、B2、B3、B4、M0、M1 的 30% FLOPs 公平对比；
- 完成 T20、T30、T40 压缩率曲线；
- 完成 A1、A2、A3、A4、A5 的消融；
- 核心结果至少 3 个随机种子；
- 所有表格结果均可追溯到配置、日志和 checkpoint；
- test split 未用于调参和选择模型。

### 15.3 方法成功判据

第一阶段工程目标为：

- T30 在真实模型中达到约 30% FLOPs 降低；
- 经最终蒸馏后，相对基础模型的绝对 mAP@0.5 降幅不超过 2 个百分点；
- 在目标 Jetson batch=1 测量中获得可重复的延迟降低；
- 主方法在同等 FLOPs 与训练预算下不劣于 Group L1，并尽可能优于 FPGM/BN Slimming。

以上数值是实验目标，不是论文预先保证。若结果未达到目标，应如实报告并分析瓶颈，不得修改评估口径或只选择有利序列。

## 16. 实施顺序

### 阶段一：可信基线

1. 固定 sequence 级 train/validation/test split；
2. 统一检测评估器；
3. 重新训练并评估完整基础模型；
4. 固定 teacher checkpoint 和实验配置。

### 阶段二：安全物理剪枝

1. 实现可变结构模型 spec 与 checkpoint 恢复；
2. 实现依赖图和 `conv1/conv2` 内部宽度剪枝；
3. 增加结构、前向、反向和保存恢复测试；
4. 实现 FLOPs/参数统计。

### 阶段三：重要性和恢复

1. 实现 Group L1；
2. 实现 Taylor 激活梯度累计；
3. 实现迭代预算、BN 重校准和短恢复；
4. 实现输出与 stage 特征蒸馏。

### 阶段四：对比和设备测量

1. 补充 FPGM 与 BN Slimming；
2. 按统一预算运行方法对比、压缩率曲线和消融；
3. 在目标 Jetson 上测量延迟、内存和功耗；
4. 将合格模型登记到 ALDPM 候选模型 catalog。

## 17. 论文表述边界

论文中可以表述：

- 使用依赖感知的结构化通道剪枝构建多个可部署候选模型；
- 使用任务损失驱动的 Taylor 重要性和蒸馏降低检测精度损失；
- 在相同 FLOPs 预算下与 L1、FPGM 和 BN Slimming 比较；
- 候选模型经过真实 Jetson 精度和延迟画像后进入在线调度空间。

在没有额外理论与大规模跨模型证据时，不应表述：

- 本方法是普适最优剪枝算法；
- 剪枝必然提高精度；
- FLOPs 降低等同于同比例真实延迟降低；
- 单一 UA-DETRAC/ResNet-50 结果可推广到任意网络和数据集；
- 剪枝本身是 ALDPM 的主要理论创新。

ALDPM 的贡献中心仍然是：离线构建具有真实设备画像的候选模型仓库，在线联合选择候选模型和执行节点。本文档规定的剪枝方法用于提高候选仓库质量，并为相关实验提供可复现基线。
