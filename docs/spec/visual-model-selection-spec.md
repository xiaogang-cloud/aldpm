# ALDPM 视觉检测模型选择与跨架构实验 Spec

> 状态：第二版模型选择决策基线（2026-08-30：V1/V2 升级为经典 SSD MultiBox）
> 适用范围：UA-DETRAC 视觉模型训练、候选模型仓库构建、Jetson 画像与跨模型调度实验  
> 上位目标：验证 ALDPM 对不同检测器代际、backbone、参数规模和设备开销的普适调度能力  
> 非目标：不宣称提出新的通用检测器或绝对 SOTA 视觉模型

## 1. 文档目的

本文档独立固定 ALDPM 第一阶段采用的视觉检测模型族、命名、实验角色、公平性约束、候选生成方式和验收标准。

ALDPM 的主要研究问题是边缘环境中的模型—节点联合调度，而不是寻找单一最高精度检测器。因此视觉实验需要同时满足：

1. 候选模型之间存在足够真实的精度、延迟、内存和能耗差异，使调度动作具有意义；
2. 模型来源知名、公开、可复现，避免使用缺少可信证据的“伪 SOTA”；
3. 能区分系统级跨模型泛化证据和视觉组件的受控比较证据；
4. 所有进入在线策略的候选都具有目标 Jetson 上的真实设备画像；
5. 模型身份、backbone、neck、head、权重和训练配方没有歧义。

## 2. 核心架构决策

第一阶段固定五个基础检测器，组成两个互补模型组：

- **传统 SSD MultiBox 组**：VGG-19、ResNet-50；
- **现代 YOLO26-family 组**：官方原生 backbone、MobileNetV4-Conv、EfficientNetV2-S。

这个集合用于扩大调度实验的模型异构性，方向成立，但必须接受以下边界：

- VGG-19/ResNet-50 + SSD 与 YOLO26-family 同时改变了 backbone、neck、head 和训练体系，只能用于系统泛化实验，不能用于归因某个视觉组件更优；
- YOLO26-family 三个模型固定相同 neck/head，只改变 backbone，才构成受控 backbone 比较；
- MobileNetV4-Conv 和 EfficientNetV2-S 版本属于项目自定义 YOLO26-family 检测器，不能称为官方 YOLO26m；
- 第一阶段不同时增加 P2 检测层、自创注意力或新 neck，避免多个变量共同变化。

## 3. 统一术语

视觉检测器拆分为：

```text
image -> backbone -> multi-scale features -> neck -> detection head -> decoded detections
```

- **Backbone**：提取视觉特征，如 VGG-19、ResNet-50、C3k2+C2PSA、MobileNetV4-Conv、EfficientNetV2-S；
- **Neck**：融合多尺度特征，如 YOLO26 的 FPN/PAN；
- **Detection head**：输出目标框、置信度和类别；
- **SSD MultiBox**：V1/V2 当前检测头，直接使用 C3/8、C4/16、C5/32 三尺度、每位置 4 个默认框和独立分类/回归卷积，无 FPN/PAN；
- **SimpleGridHead**：历史单尺度 `13 x 13 x 5` 网格检测头，旧模型 ID 与旧实验保持不变，不再作为新 V1/V2 默认架构；
- **YOLO26 Detect head**：官方端到端、NMS-free 检测头；
- **基础检测器**：未经项目压缩的可训练完整模型；
- **候选模型**：由基础检测器经过精度模式、量化、剪枝或其他已记录变换后形成的可部署实体。

文档、代码、日志和论文禁止把 backbone 称为检测头，也禁止只写“VGG-19 模型”而不说明它连接的 neck/head。

## 4. 第一阶段基础检测器

| 稳定模型 ID | Backbone | Neck / detection head | 实验角色 | 当前状态 |
|---|---|---|---|---|
| `vgg19_ssd` | VGG-19 pool3/pool4/pool5 | 无 neck；经典 SSD MultiBox 三尺度头 | 传统卷积检测基线 | 已实现；正式训练与 Jetson 画像待完成 |
| `resnet50_ssd` | ResNet-50 layer2/layer3/layer4 | 无 neck；经典 SSD MultiBox 三尺度头 | 传统残差检测基线 | 已实现；正式训练与 Jetson 画像待完成 |
| `yolo26_native` | 官方 C3k2 + SPPF + C2PSA | 官方 YOLO26 FPN/PAN + end-to-end Detect head | 现代成熟主基线；保留完整官方预训练链路 | 已在对应分支实现；训练结果见实验记录表 |
| `yolo26_mnv4` | MobileNetV4-Conv | 与 `yolo26_native` 相同的 YOLO26 FPN/PAN + Detect head | 知名移动端轻量 backbone；形成低资源工作点 | 已在对应分支实现；训练状态见实验记录表 |
| `yolo26_effv2s` | EfficientNetV2-S | 与 `yolo26_native` 相同的 YOLO26 FPN/PAN + Detect head | 知名高效 backbone；形成不同精度/开销工作点 | 已在对应分支实现；训练状态见实验记录表 |

### 4.1 官方 YOLO26 身份

`yolo26_native` 的具体规模初始采用 YOLO26m，但最终版本必须记录：

- Ultralytics 版本与 Git commit；
- 对应 YAML 和 checkpoint 文件哈希；
- 官方配置中的 depth、width 和 max_channels；
- 参数量与 MACs/FLOPs 的实际重新统计值；
- 预训练数据和权重来源。

不同 Ultralytics 版本可能修改配置与模型统计值，因此论文不得只写一个随包版本变化的 `YOLO26m` 名称。

### 4.2 自定义 YOLO26-family backbone 契约

`yolo26_mnv4` 和 `yolo26_effv2s` 必须满足：

1. 输出 P3/8、P4/16、P5/32 三层特征；
2. 使用显式 `1 x 1` adapter 对齐 YOLO26 neck 的输入通道；
3. 保持与 `yolo26_native` 相同的 FPN/PAN、Detect head、类别数和解码接口；
4. backbone 使用公开可追溯的 ImageNet 预训练权重；
5. adapter 计入模型参数量、FLOPs、延迟和内存；
6. 保存完整结构配置，不能只保存无法独立恢复的 `state_dict`；
7. 通过输入尺寸和奇偶边界测试，确保三个尺度能够正确 concat；
8. 分别验证训练态的双 head 和推理态的端到端输出。

MobileNetV4-Conv 的具体规模不得凭名称模糊决定。实现前通过 pilot 选择 Medium 或 Large，使完整检测器的参数/计算量与实验目标相符，并将选择过程记录为一次固定的 validation 决策。EfficientNetV2-S 如果导致完整检测器显著超过目标设备内存或参数预算，可在不查看 test split 的前提下改用更小的公开 EfficientNetV2 变体，但必须升级本 spec 和稳定模型 ID。

## 5. 两类实验及其证据边界

### 5.1 系统级跨模型泛化实验

使用全部五个基础检测器及其合格候选，验证：

- 状态编码器能处理不同模型族的真实画像；
- PPO 策略能在负载、带宽、队列和节点可用性变化时切换模型；
- ALDPM 相对随机、固定模型、最高精度、最低延迟和只选节点等策略改善延迟—精度折中或 SLA；
- 调度收益不是只存在于某一个 backbone 或某一种检测头上。

该实验允许各基础检测器使用公开推荐的预训练和合理训练配方，目标是构建真实可部署的高质量异构仓库。

允许表述：

- ALDPM 在包含传统与现代检测器的异构候选仓库中保持有效；
- 策略根据设备状态选择了不同精度和资源特性的候选。

禁止表述：

- YOLO26 的提升由 C3k2 或某一个 backbone 单独造成；
- 五个模型的精度差异是纯 backbone 效应；
- 某模型在参数量接近时达到普适 SOTA。

### 5.2 YOLO26-family 受控 backbone 实验

只比较：

- `yolo26_native`；
- `yolo26_mnv4`；
- `yolo26_effv2s`。

固定变量：

- sequence 级数据划分；
- 输入尺寸；
- P3/P4/P5 输出尺度；
- FPN/PAN neck；
- YOLO26 Detect head 与 loss；
- 数据增强集合；
- 最大训练 epoch、early stopping 和等价调参预算；
- validation checkpoint 选择规则；
- AP 实现和后处理；
- Jetson 测量协议。

变化变量仅为 backbone 及不可避免的通道 adapter。该实验用于回答不同知名 backbone 在 UA-DETRAC 和目标 Jetson 上形成怎样的精度—延迟—内存—能耗折中。

### 5.3 不进入第一阶段主矩阵的变量

- P2/4 小目标检测层；
- P6 大输入检测层；
- 自创 attention；
- 自创 neck；
- 改写 YOLO26 Detect head；
- 更换检测 loss；
- 多种输入分辨率联合搜索。

如果标准 P3/P4/P5 在 UA-DETRAC 小目标上成为明确瓶颈，P2 只能在五模型基线锁定后作为独立消融，并固定 backbone，不能与 backbone 替换同时发生。

## 6. 数据与训练公平性

### 6.1 数据划分

- 按视频 sequence 划分 train、validation、test；
- 禁止按帧随机划分，避免相邻帧泄漏；
- train 用于训练、剪枝校准、量化校准和蒸馏；
- validation 用于超参数、backbone 规模选择、early stopping 和 checkpoint 选择；
- test 只在所有设计锁定后用于最终报告；
- 保存 sequence 列表、文件哈希和样本/目标数量。

### 6.2 两套训练协议

为避免“真实最佳性能”和“受控因果比较”互相冲突，保留两套结果：

1. **Portfolio protocol**：每个模型采用公开推荐的预训练和合理最佳实践，用于构建调度仓库；
2. **Controlled-backbone protocol**：三个 YOLO26-family 模型共享等价训练与调参预算，用于 backbone 比较。

两套结果必须使用不同 run group，不得混进同一因果比较表。

### 6.3 统一检测指标

所有基础检测器使用同一评估器，至少报告：

- mAP@0.5；
- mAP@0.5:0.95；
- Precision；
- Recall；
- PR curve；
- AP_small 或按目标框面积划分的小目标指标；
- 每个 sequence 的指标与总体聚合结果。

SSD MultiBox 与 YOLO26 的原生后处理可以不同，但必须记录 confidence、NMS/end-to-end 模式和最大检测数。用于总体论文表格的 AP 积分、IoU 范围和 ground-truth 过滤规则必须相同。

## 7. 候选模型仓库设计

### 7.1 候选生成原则

每个基础检测器先形成未压缩 FP32 基线，再生成合格变体。候选轴可以包括：

- FP32 / FP16；
- 经设备校准的 INT8；
- 结构化剪枝强度；
- 必要时的蒸馏恢复版本。

不得把同一种剪枝实现机械应用于所有 backbone：

- ResNet-50 遵循依赖感知的残差安全剪枝 spec；
- VGG-19 可使用顺序卷积依赖组；
- YOLO26/C3k2、MobileNetV4 depthwise block 和 EfficientNetV2 fused/MBConv 必须分别建立依赖规则；
- 如果某架构无法可靠剪枝，可以只提供精度模式和量化候选，并如实记录。

调度泛化的核心是候选画像多样性，不是强制每个模型拥有相同数量或相同压缩算法的变体。但为避免动作空间偏置，每个基础检测器至少应提供两个经过验证的资源工作点；各调度基线必须共享完全相同的候选集合。

### 7.2 稳定候选 ID

候选 ID 建议格式：

```text
{base_model_id}__{transform}__{precision}__{revision}
```

示例：

```text
resnet50_ssd__unpruned__fp16__r1
yolo26_native__unpruned__fp16__r1
yolo26_mnv4__int8_calibrated__int8__r1
```

ID 一经进入正式实验不得复用给不同权重或不同结构。

### 7.3 Catalog 最低字段

每个候选必须记录：

```yaml
candidate_id:
base_model_id:
architecture_revision:
backbone:
neck:
detection_head:
framework_version:
source_commit:
checkpoint_sha256:
pretraining_source:
input_size:
num_classes:
precision:
compression_method:
compression_config:
params:
macs:
flops_convention:
dataset_version:
split_hash:
map50:
map50_95:
precision_metric:
recall_metric:
target_device:
power_mode:
latency_mean_ms:
latency_p50_ms:
latency_p95_ms:
peak_memory_mb:
energy_per_inference_mj:
warmup_ms:
switch_cost_ms:
runtime_versions:
status:
```

## 8. Jetson 画像协议

每个候选必须在每种目标设备上独立测量，至少覆盖计划中的 Jetson 型号组合。测量要求：

- batch size 固定为 1；
- 固定输入尺寸和预处理；
- 记录 CPU/GPU/DLA 执行后端；
- 固定功耗模式、频率策略和散热条件；
- 包含足够 warm-up，并在计时前设备同步；
- 报告 mean、P50、P95 和样本数；
- 测量峰值内存与单次推理能耗；
- 分开报告纯推理、端到端、首次加载、预热和模型切换成本；
- 失败、OOM、不支持的算子和 fallback 必须进入 catalog，不能静默删除。

理论参数量和 FLOPs 只用于解释结构，不能代替设备画像。MacBook Air M5 仅用于开发、smoke test 和可选微调，论文中的边缘调度结论以目标 Jetson 实测为准。

## 9. 调度实验公平性

所有在线策略和基线必须共享：

- 完全相同的候选 ID 集合；
- 完全相同的模型—设备画像矩阵；
- 相同帧到达轨迹、带宽轨迹和背景负载；
- 相同节点上下线事件；
- 相同模型驻留、加载、预热和切换规则；
- 相同随机种子集合；
- 相同 SLA 和奖励参数；
- 相同端到端计时边界。

至少比较：

- ALDPM；
- 随机模型与节点；
- 固定最高精度模型；
- 固定最低延迟模型；
- 固定模型、只选节点；
- 固定节点、只选模型；
- 最小队列或轮询启发式。

此外执行 leave-one-family-out 测试：训练或调参时移除一个基础模型族，在测试时检查加入未见画像分布的候选后策略是否仍能合理决策。若当前策略使用固定离散 `model_id`、无法直接处理新候选，则该实验应暴露这一限制，并推动候选条件化策略设计；不得把固定动作头上的多模型训练误称为对未见模型的零样本泛化。

## 10. 正式实验矩阵

### 10.1 基础检测器验证

| ID | 基础检测器 | 必需结果 |
|---|---|---|
| V1 | `vgg19_ssd` | 收敛曲线、统一 AP、参数/FLOPs、Jetson 画像 |
| V2 | `resnet50_ssd` | 收敛曲线、统一 AP、参数/FLOPs、Jetson 画像 |
| V3 | `yolo26_native` | 官方权重迁移记录、统一 AP、参数/FLOPs、Jetson 画像 |
| V4 | `yolo26_mnv4` | 三尺度 shape、adapter、预训练迁移、统一 AP、Jetson 画像 |
| V5 | `yolo26_effv2s` | 三尺度 shape、adapter、预训练迁移、统一 AP、Jetson 画像 |

### 10.2 视觉受控实验

| ID | 对比 | 目的 |
|---|---|---|
| C1 | 三个 YOLO26-family backbone | 精度—延迟—内存—能耗折中 |
| C2 | 各 backbone 随机初始化 vs ImageNet 预训练 | 预训练贡献与迁移公平性 |
| C3 | 相同 head、相同预算的多随机种子 | 稳定性和方差 |

### 10.3 调度泛化实验

| ID | 候选仓库 | 目的 |
|---|---|---|
| S1 | 只含 SSD MultiBox 组 | 传统检测器组调度基线；历史 SimpleGrid 结果单列 |
| S2 | 只含 YOLO26-family 组 | 固定检测体系内的调度效果 |
| S3 | 全部五个基础检测器及变体 | 跨代际、跨 head 的异构调度主实验 |
| S4 | 候选数和每族工作点数量平衡后的仓库 | 排除某模型族候选数更多造成的动作偏置 |

每个核心结果至少运行 3 个随机种子，并报告均值、标准差或置信区间。

## 11. 当前事实与阻塞项

- V1/V2 新实现位于 `vision_models/classic_ssd.py`，模型 ID 为 `vgg19_ssd`、`resnet50_ssd`，revision 为 `classic_ssd3_v1`。
- 新配置为 `vision_experiments/vgg19_ssd.yaml`、`resnet50_ssd.yaml`，入口为 `tools/train_ssd.py` 和 `tools/evaluate_ssd_coco.py`。
- 当前 dev 工作区同时提供两个骨干；旧 `codex/dev_vgg19_simp` / `codex/dev_resnet50_simp` 分支及其训练任务没有改写，旧记录仍表示 SimpleGrid。后续部署新版本须显式使用新源码、配置与入口。
- V3/V4/V5 的 YOLO26 实现已存在于对应分支，实际训练状态以 `docs/实验记录表.md` 为准，不能沿用第一版“尚未接入”的旧判断。
- SSD 是结构完整的传统基线，不是刻意降低性能；不保证其 AP 必然低于 YOLO，也不保证 VGG/ResNet 的设备成本更低。
- 新 SSD 正式训练、完整 canonical AP 和 Jetson 画像尚待完成；历史 SimpleGrid 的指标、剪枝脚本与 checkpoint 不自动适用于新架构。
- 数据划分不变；配置仍为 SSD 416、YOLO 640，因此五模型实验不是仅改变 backbone 的受控比较。

具体架构、训练参数、兼容边界和操作命令见 [经典 SSD 检测头 Spec](classic-ssd-head-spec.md)。

## 12. 实施顺序

### 阶段一：统一数据与评估

1. 修复并固定 UA-DETRAC sequence split；
2. 建立统一数据适配层和标准评估器；
3. 固定输入、类别、AP 版本和结果产物格式。

### 阶段二：恢复传统基线

1. 两个骨干统一接入三尺度经典 SSD MultiBox，使用独立模型 ID 和配置；
2. 保留全部 GT 框，使用 torchvision SSD matching、loss、解码与 NMS；
3. 使用独立训练/评估入口，禁止恢复旧 SimpleGrid 检测器权重；
4. 重新训练 FP32 基础模型并测量设备画像，不复用旧 AP/延迟/参数量。

### 阶段三：接入 YOLO26-family

1. 锁定 Ultralytics 版本和官方 YOLO26m；
2. 接入 `yolo26_native`；
3. 实现统一 backbone adapter 接口；
4. 依次接入 MobileNetV4-Conv 和 EfficientNetV2-S；
5. 完成 shape、前向、反向、保存恢复和权重迁移测试。

### 阶段四：候选生成与画像

1. 为每个基础检测器生成至少两个有效资源工作点；
2. 在所有目标 Jetson 上完成精度、延迟、内存、能耗和切换画像；
3. 写入不可变候选 ID 和完整 catalog。

### 阶段五：调度实验

1. 完成 S1—S4 候选仓库实验；
2. 所有策略共享轨迹和候选集；
3. 完成动态负载、带宽、队列和节点下线场景；
4. 报告调度收益、稳定性和失败案例。

## 13. 验收标准

### 13.1 模型身份

- 五个基础检测器均可由独立配置在新进程中构造；
- 模型 ID、backbone、neck、head 和 checkpoint 一一对应；
- 自定义 YOLO26-family 不冒充官方 YOLO26m；
- 所有预训练权重有来源和哈希。

### 13.2 正确性

- 五个模型均能完成至少一次训练态前向、反向和优化器更新；
- 保存恢复前后的输出在容差范围内一致；
- YOLO26-family 三个 backbone 均输出正确 P3/P4/P5 shape；
- 统一评估器能处理 SSD 和 YOLO26 输出；历史 SimpleGrid 入口保留；
- test split 不用于模型选择或超参数调整。

### 13.3 实验完整性

- 完成 V1—V5；
- 完成 C1 和 C3；
- 完成 S1—S4；
- 每个基础检测器至少两个合格工作点；
- 每个候选在每个目标 Jetson 上有真实画像；
- 所有调度基线使用相同候选集合和动态轨迹；
- 核心结果至少 3 个随机种子。

### 13.4 成功判据

本模型选择方案成功不要求任一自定义模型超过公开 SOTA，而要求：

- 五个基础检测器形成可测量且非退化的精度—延迟—资源差异；
- 三个 YOLO26-family 模型在固定 head 下得到可信、可复现的 backbone 折中结果；
- ALDPM 在 S1、S2、S3 中相对简单策略表现出一致的动态调度价值；
- S4 证明主要结论不是由某个模型族候选数量更多造成；
- 所有结论都能追溯到配置、权重、日志、catalog 和设备原始测量。

## 14. 论文表述边界

可以表述：

- 选取经典 VGG/ResNet、成熟 YOLO26 以及知名高效 backbone，构建跨检测器代际的异构候选仓库；
- 在固定 YOLO26 neck/head 下比较三种 backbone 的设备侧折中；
- 通过统一候选仓库和动态轨迹验证联合调度策略；
- 视觉模型用于扩大真实候选空间，ALDPM 的贡献中心仍是模型—节点联合调度。

不应表述：

- MobileNetV4 或 EfficientNetV2 替换版是官方 YOLO26m；
- 五个基础检测器的差异证明了某个 backbone 的因果优势；
- 单一 UA-DETRAC 结果证明调度或剪枝对任意视觉任务普适；
- 未经同协议验证的模型达到绝对或通用 SOTA；
- 参数量或 FLOPs 下降等同于 Jetson 延迟、内存或能耗同比下降。
