# Model Library — 五组原始视觉模型

初始化预训练权重已集中到 [pretrained_weights/](pretrained_weights/README.md)，每组`weights/pretrained.*`链接到对应文件；它们与训练后的`weights/original.pt`严格区分。迁移前后五份初始化文件SHA均通过，锁文件内容不变。

这里是当前 `master` 的五模型交付入口。每组有模型代码、推理/训练/统一验证脚本、训练日志、评测结果和原权重说明；不依赖切换五个实验分支。

| ID | 模型目录 | 原权重轮次 | COCO AP50-95 | 输入 |
|---|---|---:|---:|---:|
| V1 | [VGG-19 + SSD](v1_vgg19_ssd/README.md) | 16 | 53.55% | 416 |
| V2 | [ResNet-50 + SSD](v2_resnet50_ssd/README.md) | 16 | 54.18% | 416 |
| V3 | [YOLO26m Native](v3_yolo26_native/README.md) | 14 | 67.07% | 640 |
| V4 | [MobileNetV4 + YOLO26](v4_yolo26_mnv4/README.md) | 13 | 63.39% | 640 |
| V5 | [EfficientNetV2-S + YOLO26](v5_yolo26_effv2s/README.md) | 6 | 67.58% | 640 |

“原权重”指**原始训练 checkpoint，未剪枝、未量化、未重新序列化**，不是初始化ImageNet/COCO权重。V1/V2只比较了loss-best与last；表中轮次不是遍历所有epoch后选出的AP最优。

## 每组目录

```text
vX_model/
├── model.py                 # 模型代码/专属工厂；SSD共用未改动的MultiBox实现
├── infer.py                 # 单图推理，输出原图坐标JSON
├── validate.py              # 固定完整val的统一COCO评测
├── train.py + train.yaml    # 显式重跑入口；新输出位置，不覆盖历史训练
├── weights/
│   ├── original.md          # 原权重身份、哈希、来源与精度说明
│   └── original.pt          # 仅下载完成且校验通过后出现
├── training/                # 原始逐轮日志、服务器配置、provenance
├── validation/              # 原始metrics、GT与detections
└── manifest.json            # 本目录每个交付文件的来源/大小/SHA-256
```

V4/V5另有 `registry.py` 和 `configs/`。共享SSD、数据、评分、训练包及工具均已收进本模型库，不复制五份。旧YOLO pickle模块名由`compat.py`在加载前注册兼容别名，根目录不再保留`vision_*`包。请通过模型库入口加载旧权重，勿直接裸调用未注册的`torch.load`。

## 下载与验收

```bash
python model_library/tools/sync_model_library.py              # 将已经下载并核验的文件放入模型库
python model_library/tools/sync_model_library.py --check-only # 只检查；缺文件退出码2，全部文件通过退出码0
```

下载仍使用既有 `trained_weights/` / `runs/` 作为暂存，避免打断续传。同步只接受完整文件，使用硬链接（跨文件系统才复制）；不改写checkpoint、不用partial伪装权重。**原权重和原始JSON不要原地编辑**，新实验必须使用新目录。源文件保留，后续单独移除一条硬链接也不会丢失另一份。

大权重、大型COCO JSON、数据集不提交到Git；本地模型目录与Git源码是两部分交付。Git跟踪manifest、五份权重说明、原始指标、训练日志和配置。状态输出的“文件完整”不等于模型加载、Jetson/TensorRT兼容性已经验证。

[训练说明与结果解读](../docs/training/README.md) · [详细实验记录](../docs/training/experiment_records.md) · [安装与复现](../docs/training/reproduce.md) · [迁移/回退说明](../docs/training/repository_layout.md)
