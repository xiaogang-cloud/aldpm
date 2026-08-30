# 原权重：V3 / yolo26_native

库内文件统一命名为 `original.pt`，指本实验原始训练checkpoint，**未剪枝、未量化、未重新序列化**，不是ImageNet/COCO初始化权重。下面保留原文件名与来源说明；库内模型代码为 `../model.py`，评测数据为 `../validation/`，训练记录为 `../training/`。下载及SHA通过前不会创建完整 `original.pt`，状态见全库检查命令。原权重SHA为 `6512955bc4c0b26257c23313d67b504f2ce1066cb4d050f71d33b21f560b5048`。

# V3 YOLO26 Native 最佳权重

## 文件

- Checkpoint：`yolo26_native_epoch14_best.pt`
- SHA-256：`6512955bc4c0b26257c23313d67b504f2ce1066cb4d050f71d33b21f560b5048`
- 文件大小：175,031,343 bytes
- Ultralytics checkpoint 格式：`.pt`

## 模型与源码

- 实验 ID：V3
- 模型 ID：`yolo26_native`
- 模型：YOLO26m Native，单类别 vehicle detection
- 项目分支：`codex/dev_yolo26_native`
- 项目 commit：`fef2bba3d1ca174632c379b846c1ebc55b0c1ed1`
- Ultralytics commit：`4b39631bbd59ebc9fb71d2fc524549809b278a1e`
- 初始权重：`yolo26m.pt`，实际迁移 756/768 items，`nc=80 → 1`

## 训练

- 日期：2026-08-28
- 硬件：2 × NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB
- 并行：PyTorch DDP，GPU 0/1
- 输入：640 × 640
- Global batch：128（64/GPU，accumulation 1）
- Optimizer：AdamW，初始 LR `0.001`，weight decay `0.0005`
- 训练记录：共完成 26 轮，用户手动停止；本权重来自第 14 轮的最佳 validation fitness
- 第 14 轮训练期内部指标：mAP50 `0.92036`，mAP50-95 `0.71543`

## Canonical validation

- Split：固定 `val`，未使用 test
- 数据：16,473 images，121,644 vehicle GT boxes
- 设置：score threshold `0.001`，传入NMS IoU `0.5`但YOLO26 end-to-end路径实际跳过传统NMS；ignored-region IoA `0.5`，COCO IoU `0.50:0.95`，`maxDets=100`
- AP50-95：`0.670740`
- AP50：`0.877135`
- AP75：`0.793216`
- AP small / medium / large：`0.406064 / 0.637871 / 0.794451`
- AR100：`0.713713`
- 完整结果：`runs/vision_pro6000_2gpu/yolo26_native/validation_coco/metrics.json`

## 加载示例

```python
from ultralytics import YOLO

model = YOLO("model_library/v3_yolo26_native/weights/original.pt")
```

该 checkpoint 是第 14 轮最佳点；疑似过拟合 / 平台趋势出现在后续第 15–26 轮，不应将本 checkpoint 本身标记为过拟合权重。
