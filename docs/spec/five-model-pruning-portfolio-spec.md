# 五模型结构化剪枝与 TensorRT 候选库

2026-08-31 用户批准实施；本文件规定本次候选库，不改写历史剪枝实验。

## 输出与原权重保护

- 统一输出根目录：`model_library/runtime/experiments/pruning_portfolio_20260831/`。
- 所有原模型副本、剪枝 checkpoint 放在根目录的 `models/` 一个文件夹中，通过模型 ID 和档位区分。
- 五份 `model_library/v*/weights/original.pt`、原始评测 JSON 与训练记录不可修改。
- 原模型使用 SHA-256 一致、不同 inode 的独立副本；禁止链接到原文件后原地修改。
- 结构描述、剪枝历史、校准样本列表、恢复配置、版本和日志随候选归档。
- `planned_candidates.json` 只是计划，不能被调度器当作已完成 catalog。

## 实验矩阵

五族为 vgg19_ssd、resnet50_ssd、yolo26_native、yolo26_mnv4、yolo26_effv2s。
每族 P0 原版 + P1–P9 剪枝版，共 50 个结构；同一结构/权重各导出 FP32 和 FP16，
共 100 个逻辑部署候选，各目标设备独立构建和验证 engine。INT8 不在本轮范围。
P0 指指定原 checkpoint，不额外训练一个新 baseline 冒充原版。

探索全模型 FLOPs 降低率：0/10/20/30/40/50/60/70/80/85%。这些不是达成承诺。
Pilot 根据结构可行性、恢复后精度与设备画像调整网格，最终保留原版加九个有区别的档位。
若压缩范围不足以产生十个有效点，如实记录，不复制模型凑数。

## 生成方法

采用依赖感知物理通道剪枝，使用检测损失的一阶 activation×gradient Taylor 重要性，
按归一化组重要性/可节省 FLOPs 排序。每轮约降低原模型 3–5% FLOPs，重新评分。
先扫描浅/中/深层敏感度，再由浅到深扩大可剪范围；浅层小幅起步，不按层号定义压缩强度。
优先通道对齐 8；最小宽度、分组和 attention 约束由模型适配器决定，不盲目统一剪枝率。

架构边界：

- VGG SSD：卷积与所有消费者联动，包含下一 stage 和三个 SSD 分类/回归头输入；无 BN。
- ResNet SSD：先剪 bottleneck 内部 conv1/conv2；输出宽度压缩必须整组处理残差、
  downsample、后续 block 和 SSD 头，未经验证不得放开。
- Native YOLO：C3k2/neck 的 concat、split、shortcut 联动；初期保护 C2PSA，
  attention 隐藏维度/头数约束经过验证后才能纳入。
- MobileNetV4：pointwise/扩展通道与 depthwise 的 in/out/groups 联动，随后 adapter/neck。
- EfficientNetV2-S：Fused-MBConv/MBConv 与 depthwise、SE、projection、残差联动。
- YOLO 训练双 head、推理 head 均须验证；分类/框输出语义、尺度和空间尺寸不改变。

## 恢复和数据

固定原 train/validation sequence split，test 不用于选择/校准/停止。
训练集固定子集估计 Taylor 和校准 BN，逐轮 BN 重校准（存在 BN 时）及 2–3 epoch 短恢复。
最终微调预算在 pilot 后固定，记录各档累计训练步数，不能假装累计预算相同。
首轮普通恢复、不做 KD；KD 与算法方法比较作为独立实验。
不得人为欠训练、改阈值、破坏权重制造低精度。旧 spec 的“掉 2 个点停止”不适用于本轮。
结构非法、非有限值、检测失效或低于预先锁定的可用下限时停止并保留失败证据。

低精度端先探索原 AP50–95 的 40–60% 相对保留率，非固定绝对 AP 和非保证指标。
档位应覆盖原精度到低精度区间，同时报告 AP50、AP50–95、AP_small、Recall 和逐序列结果。

## 导出和验证顺序

先完成五个 P0 的加载、PyTorch→ONNX→TRT FP32/FP16，再批量剪枝。
SSD 416、YOLO 640；不混入降分辨率、删除检测尺度或更换骨干。
保持 SSD 解码/NMS 和 YOLO end-to-end 原有协议；统一 canonical COCO 评分。
严格 FP32 对照关闭 TF32；FP16 如含 FP32 算子，记录实际逐层精度，不伪称纯 FP16。
按目标 JetPack/CUDA/TensorRT 版本实现构建；不认为桌面 GPU engine 能直接部署 Jetson。

每候选：新进程恢复、前后输出一致性、训练反向、参数量、MACs/FLOPs 口径、
完整 validation、batch1 纯推理和端到端 P50/P95、内存、能耗、加载/预热/切换开销。
CPU/MPS smoke 不替代正式 GPU 验证，理论 FLOPs 不替代 Jetson 实测。
失败/OOM/不支持算子显式登记，不伪造成功产物。

## 调度交付

最终 catalog 只含实际生成且有可追溯验收结果的候选，并记录设备兼容状态。
检查重复和被支配候选；依据预先定义的负载/SLA/内存场景检查选择价值。
不保证十档全部被 RL 选择，不为保证每档被选中而定制场景或奖励。
先做单族单精度十档实验，再组合多个模型族。本轮不改 PPO 和根 model_catalog.json。

## 阶段

1. 隔离副本、哈希和环境/设备预检。
2. 五个原模型加载及 TRT 基线。
3. 五族轻/中/重 pilot，锁定层约束、恢复预算和档位。
4. 生成九档剪枝模型、恢复、完整验证。
5. 设备画像和候选归档；核心正式结果补齐三种随机种子，报告方差。

状态以输出目录实测记录为准，本 spec 不表示上述阶段已完成。

## 2026-08-31 本地执行范围补充

用户后续明确“先本地剪”“本地确保能前向，服务器开好后完整 COCO 验证”。
因此当前阶段允许先生成未恢复的真实物理剪枝档位，验证前向、真实检测损失反向、
保存恢复和新进程加载；恢复训练、完整 COCO、TRT 构建分别标记 pending。
本地小样本 Taylor 只是探索校准，不冒充最终档位选择或完整精度评估。
最终档位必须在服务器验证后决定，不以无标注的随机输入判断检测精度。
