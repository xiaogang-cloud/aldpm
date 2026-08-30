# 原权重：V4 / yolo26_mnv4

库内文件统一命名为 `original.pt`，指本实验原始训练checkpoint，**未剪枝、未量化、未重新序列化**，不是ImageNet/COCO初始化权重。下面保留原文件名与来源说明；库内模型代码为 `../model.py`，评测数据为 `../validation/`，训练记录为 `../training/`。下载及SHA通过前不会创建完整 `original.pt`，状态见全库检查命令。原权重SHA为 `3ed8862fc0064d860cd072c4c410a71d277ebe8061a3c51317b6a6fc0df5b8b6`。

# V4 MobileNetV4 + YOLO26：第13轮最佳权重

- 文件：`yolo26_mnv4_epoch13_best.pt`，42,299,485 bytes。
- SHA-256：`3ed8862fc0064d860cd072c4c410a71d277ebe8061a3c51317b6a6fc0df5b8b6`。
- 来源：`runs/vision_pro6000_2gpu/yolo26_mnv4/weights/best.pt`；训练validation fitness最佳第13轮，不是按全部轮次canonical AP排序。
- 模型ID：`yolo26_mnv4`；timm MobileNetV4-Conv-Medium + adapters + YOLO26m规模neck/end-to-end Detect，单类别vehicle，640输入。
- 训练：离线ImageNet backbone、随机neck/head；2×RTX PRO6000 DDP，batch320（160/GPU），AMP/TF32，AdamW LR.001，warmup3/cosine，seed42。计划35轮，实际33轮early stopping；源码基线`cb7155c0`。

## 统一 COCO val

| AP50-95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AR100 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.633870276011034 | 0.8608922596309816 | 0.7565971036709503 | 0.3880504656641427 | 0.596293743421055 | 0.7681833422447886 | 0.6820303508598863 |

完整val16,473图、121,644GT、162,618预测；score.001，ignored IoA.5，COCO IoU.50:.95，maxDets100。YOLO26 end-to-end实际跳过传统NMS，不能把传入NMS.5当成执行了NMS。未使用test。

三份原始JSON在`runs/vision_pro6000_2gpu/yolo26_mnv4/validation_coco/`；训练配置/日志为同模型目录`args.yaml`/`results.csv`；版本、选择轮次溯源见`run_metadata.md`。文件哈希和归档状态见交付manifest/state。

需使用与训练一致的Ultralytics和本项目自定义模型注册代码；加载入口参照`tools/evaluate_yolo_coco.py --model-id yolo26_mnv4`。不是独立通用Ultralytics模型，未转ONNX/TRT。本地加载检查待完整下载后记录。
