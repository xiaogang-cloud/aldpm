# V5 — yolo26_effv2s

原始训练模型（未剪枝、未量化）；选定第 **6** 轮，统一val AP50-95 **67.58%**。由训练期validation fitness选出，不是重新按canonical AP遍历选择。

- `model.py`：模型构建；自定义backbone注册位于 registry.py，结构YAML在 configs/。
- `weights/original.pt` + [原权重说明](weights/original.md)：只有下载SHA校验通过才落盘。
- `training/`：完整逐轮日志与实际训练配置（保留服务器原文）；`train.yaml` 是修改了输出路径的本地重跑配置。
- `validation/`：metrics与原始COCO JSON；`manifest.json`：精确来源、轮次、字节数与哈希。

在仓库根目录、正确依赖环境下使用：

```bash
python model_library/v5_yolo26_effv2s/infer.py --image /absolute/path/image.jpg --device 0 --output /tmp/V5_prediction.json
python model_library/v5_yolo26_effv2s/validate.py --device 0 --output-dir runs/revalidation/yolo26_effv2s
python model_library/v5_yolo26_effv2s/train.py --device 0,1
```

`--help`不需要加载torch。默认验证只允许固定val，拒绝test和截断评测；不会自动运行任何训练。推理的score阈值仅用于单图可视结果，不能当COCO评测阈值。环境、数据和复现限制见[训练文档](../../docs/training/README.md)。
