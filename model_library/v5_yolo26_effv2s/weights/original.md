# 原权重：V5 / yolo26_effv2s

库内文件统一命名为 `original.pt`，指本实验原始训练checkpoint，**未剪枝、未量化、未重新序列化**，不是ImageNet/COCO初始化权重。下面保留原文件名与来源说明；库内模型代码为 `../model.py`，评测数据为 `../validation/`，训练记录为 `../training/`。下载及SHA通过前不会创建完整 `original.pt`，状态见全库检查命令。原权重SHA为 `39285d77d53721fb4058c6496285dd5e6a9e39819d16971db5c669151c392b5c`。

# V5 EfficientNetV2-S + YOLO26：第6轮最佳权重

- 文件：`yolo26_effv2s_epoch06_best.pt`，273,218,773 bytes。
- SHA-256：`39285d77d53721fb4058c6496285dd5e6a9e39819d16971db5c669151c392b5c`。
- 来源：`runs/vision_pro6000_20260830_noamp/yolo26_effv2s/weights/best.pt`；第6轮（内部epoch5）训练validation fitness最佳，不是按全部轮次canonical AP排序。
- 模型ID：`yolo26_effv2s`；TorchVision EfficientNetV2-S + adapters + YOLO26m规模neck/end-to-end Detect，单类别vehicle，640输入。
- 训练：离线ImageNet backbone、随机neck/head；2×RTX PRO6000 DDP，batch64（32/GPU）、nbs128，warmup后累积2；AMP关闭、TF32开启。AdamW LR.001，warmup3/cosine，seed42，计划16轮，实际13轮后用户停止；不是旧AMP开启smoke。
- 源码基线`834d9820`快照，实际torch2.8+cu128/Ultralytics8.4.130及服务器补丁。保存路径含nan_to_num修复，保存权重有限不能单独证明训练期间无异常。

## 统一 COCO val

| AP50-95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AR100 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.6757805638173322 | 0.8839711279958579 | 0.8026745583995728 | 0.401120959974076 | 0.6551650236327283 | 0.7781684813309766 | 0.7228593272171253 |

完整val16,473图、121,644GT、190,056预测；score.001，ignored IoA.5，COCO IoU.50:.95，maxDets100。YOLO26 end-to-end实际跳过传统NMS。未使用test。

三份原始JSON在`runs/vision_pro6000_20260830_noamp/yolo26_effv2s/validation_coco/`；训练配置/日志为同目录`args.yaml`/`results.csv`；精确命令/环境见`run_metadata.md`。文件哈希和归档状态见交付manifest/state。

需使用训练兼容的Ultralytics和本项目自定义模型注册代码；加载入口参照`tools/evaluate_yolo_coco.py --model-id yolo26_effv2s`。不是独立通用Ultralytics模型，未转ONNX/TRT。本地加载检查待完整下载后记录。
