# V1/V2 经典 SSD MultiBox 检测头 Spec

> 版本：`classic_ssd3_v1`，2026-08-30。V1/V2 的新默认架构；历史 SimpleGrid 继续保留。
> 定位：传统、简单且可训练的检测基线，不追求 SOTA，不通过损坏训练或删减 GT 人为降低精度。

## 1. 选择与身份

采用 [SSD: Single Shot MultiBox Detector（ECCV 2016）](https://arxiv.org/abs/1512.02325)
的经典默认框、多尺度预测和 MultiBox loss；复用
[TorchVision 0.21.0 SSD 实现](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/detection/ssd.py)。

这是 **VGG-19 / ResNet-50 + 三尺度 SSD-style 检测器**，不是官方 SSD300-VGG16 或 SSD512，
也不是 SSDLite。没有新增 FPN/PAN、attention、额外特征层、YOLO head 或额外检测预训练。
新的 V1/V2 不保证精度、延迟或参数量的排名；必须实测后才能与 V3/V4/V5 比较。

| 实验角色 | 新模型 ID | Backbone 特征来源 | 通道数 C3/C4/C5 | 检测头 |
|---|---|---|---|---|
| V1 | `vgg19_ssd` | VGG-19 pool3 / pool4 / pool5 | 256 / 512 / 512 | TorchVision SSD MultiBox |
| V2 | `resnet50_ssd` | ResNet-50 layer2 / layer3 / layer4 | 512 / 1024 / 2048 | 相同 SSD MultiBox 结构 |

实现文件：`model_library/vision_models/classic_ssd.py`。同一份代码构造两个模型；不依赖旧分支的 `vgg-19/detector.py`。
训练时落地在dev；当前已整理到master的`model_library/v1_vgg19_ssd`和`v2_resnet50_ssd`。旧 `codex/dev_vgg19_simp` / `codex/dev_resnet50_simp` 分支快照不改写。
旧分支、已启动的任务、SimpleGrid checkpoint 和旧评测入口继续代表历史架构。

## 2. 固定架构

- 输入：RGB，固定 resize 到 416×416；归一化由 SSD 内部完成，采用 ImageNet mean/std。
- 三层特征：stride 8/16/32，空间尺寸 52×52、26×26、13×13。
- 每层独立的 3×3 分类卷积和 3×3 回归卷积，不融合不同尺度的特征。
- 每位置 4 个默认框：两个正方形尺度、长宽比 2 和 1/2。
- `DefaultBoxGenerator` scales 固定 `[0.04, 0.16, 0.40, 0.80]`；最后一项用于末层第二个正方形的几何平均尺度；不通过 test 数据拟合 anchors。
- 默认框总数：`4 × (52² + 26² + 13²) = 14,196`。
- 类别数为 2：背景 0、vehicle 1；外部任务仍是单类别车辆检测，不是两个前景类别。
- 原始头输出：分类 `[B,14196,2]`、框偏移 `[B,14196,4]`。
- 推理输出：每图 `boxes[N,4]`、`scores[N]`、`labels[N]`，框为原图绝对 xyxy 坐标。

这消除了旧 target encoder 每个 13×13 网格只保留一个 GT 的限制，但不保证任意密度、
完全重合的目标都能区分；默认框匹配和 NMS 仍有局限。

## 3. 标注、损失与后处理

数据入口 `model_library/vision_data/ssd_manifest.py` 复用现有 JSONL manifest，不重新划分 UA-DETRAC。
所有有效 vehicle 框都保留，空图用 `[0,4]` boxes 和空 labels；不经过旧 `_encode_target`。
水平翻转同步更新原图坐标，网络内部统一 resize 图像和框，避免重复归一化或错位。

训练使用 TorchVision SSD 原生实现：IoU 0.5 匹配和 GT 最佳默认框补匹配；
Smooth L1 框回归；背景/车辆 softmax cross entropy；hard-negative mining 的负正比 3:1。
**保留原生 SSD 行为**：无正样本的图片不会选出 hard negatives，全空 batch 损失为零；
没有引入额外背景损失，不应拿大量纯背景图训练本配置。

本次沿用既有管线的 ignored-region 边界：训练只输入 vehicle GT，不对 ignored 区域加 loss mask；
统一评估在 COCOeval 之前过滤 prediction 自身面积被 ignored region 覆盖 IoA ≥0.5 的框。
不能宣称已经实现 KITTI DontCare 等其他数据集的完整训练/评估协议。

统一推理设置：score threshold 0.001，NMS IoU 0.5，NMS 前每类最多 1,000 个候选，
每图最终最多 100 个预测；使用 `model_library/vision_eval/coco_detection.py` 的 COCO AP/AR。

## 4. 训练与可复现性

最初配置现归档为 `model_library/legacy/configs/vgg19_ssd.yaml`、`resnet50_ssd.yaml`；当前可运行配置为两个模型库目录的`train.yaml`，实际服务器原始配置在`training/config.yaml`。
独立依赖 `requirements-ssd.txt` 固定 torch 2.6.0 / torchvision 0.21.0，不能覆盖现有 YOLO 训练环境。

| 项目 | 新 SSD 初始配置（不是已完成训练的观测值） |
|---|---|
| 初始化 | 现有本地 ImageNet 骨干权重；SSD 分类/回归头 Xavier 随机初始化 |
| 优化器 | AdamW，LR 0.0003，weight decay 0.0001，betas 0.9/0.999 |
| batch | 每步 16，梯度累积 4，名义 effective batch 64；最后不足组按实际图数归一化 |
| 训练预算 | 最多 100 epoch，3 epoch warmup + cosine，最低 LR 比例 0.03 |
| 增强 | 水平翻转 0.5；ColorJitter brightness/contrast 0.15、saturation 0.10、hue 0.02；无 mosaic |
| 精度 | CUDA 上 AMP FP16 / TF32；CPU smoke 不启用 AMP |
| 选择 checkpoint | 最低 validation 总 loss，patience 20，min delta 0.0001 |
| seed | 42，原 sequence split seed 20260828 不变 |
| 并行 | 当前入口只支持单设备；不使用旧训练队列或 DDP 入口启动新模型 |

validation loss 在骨干 eval 状态下计算，不更新 ResNet BatchNorm 的运行统计。
日志单独记录分类/回归 loss；`best.pt` / `last.pt` / 周期 checkpoint 包含完整 config、
模型 ID、架构 revision、optimizer/scheduler/scaler、随机数和 DataLoader generator 状态。
manifest、源文件、初始化权重 SHA-256 及框架版本写入 provenance；resume 必须一致。
manifest 哈希不等于图像内容哈希，训练期间图像文件必须保持不变。
新运行拒绝复用非空输出目录，旧 SimpleGrid checkpoint 明确拒绝恢复。

## 5. 操作入口

在项目根目录，使用独立 SSD Python 环境：

```bash
python -m pip install -r requirements-ssd.txt
python model_library/v1_vgg19_ssd/train.py --device cuda:0
python model_library/v2_resnet50_ssd/train.py --device cuda:0
```

同一 GPU 上两次正式训练顺序执行，不要同时启动。训练器不下载权重。
两份配置输出到 `runs/vision/vgg19_ssd_v1`、`runs/vision/resnet50_ssd_v1`，不覆盖旧目录。
小样本 smoke 必须用独立 config/输出目录，加 `--limit N`；不得混入正式 AP 表。

```bash
python model_library/tools/evaluate_ssd_coco.py \
  --manifest datasets/UA-DETRAC/derived/manifests/val.jsonl \
  --checkpoint runs/vision/vgg19_ssd_v1/best.pt \
  --output-dir runs/vision/vgg19_ssd_v1/validation_coco --device cuda:0
```

ResNet 使用相应 checkpoint / 输出路径。完整评估不得加 `--limit`。
保存 `metrics.json`、`ground_truth.coco.json`、`detections.coco.json`。
现有 supervisor 的分支参考表仍对应历史 SimpleGrid；新 SSD 的命令和模型身份以本 spec 为准。

## 6. 历史与实验边界

- 旧 `vgg19_simplegrid` / `resnet50_simplegrid` 和 `13×13×5` 前向记录不改名、不复制指标到 SSD。
- 新 SSD 只迁移 ImageNet backbone，不迁移旧检测头，不从旧 SimpleGrid best/last 接着训练。
- 新候选必须重测参数、FLOPs、AP、Jetson 延迟/显存/能耗；旧剪枝工具尚未适配新多分支检测头。
- V1/V2 的 416 输入、loss、preprocessing 和初始化与 YOLO 不同，五模型只用于异构系统实验，
  不能把五者的差异解释成单一 backbone 效果。
- 新模型未完成正式训练前，在实验记录表填写实际检测头和“待训练”，不能填预期精度。

## 7. 验证要求

`model_library/sourcecode/tests/test_classic_ssd.py` 检查两个骨干的真实 416 三尺度输出、14,196 个默认框、
旧同一网格内两个 GT 的独立匹配、混合正样本/空图 loss、骨干梯度、优化器更新、
validation 不污染 BN、原图坐标、checkpoint 严格恢复和配置变化拒绝 resume。
此外用实际 UA-DETRAC 图像、本地预训练权重完成训练/评估入口 smoke。
smoke 通过仅表示程序链路可运行，不等于已收敛，也不是正式检测精度或 Jetson 性能证据。
