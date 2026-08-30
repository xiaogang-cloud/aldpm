# 初始化预训练权重（不是训练完成后的原权重）

五份真实文件统一存放在此；每个模型的`weights/pretrained.*`链接到对应文件。全部已按[原锁文件](../pretrained_weights.lock.json)核验大小和SHA-256，锁文件内容未改。

| 实验 | 文件 | 初始化用途 |
|---|---|---|
| V1 | vgg19-imagenet.safetensors | ImageNet VGG-19 backbone |
| V2 | resnet50-11ad3fa6.pth | ImageNet ResNet-50 backbone |
| V3 | yolo26m.pt | 官方COCO YOLO26m；训练时迁移为单类vehicle |
| V4 | mobilenetv4_conv_medium.e500_r256_in1k.safetensors | ImageNet MobileNetV4 backbone |
| V5 | efficientnet_v2_s-dd5fe13b.pth | ImageNet EfficientNetV2-S backbone |

训练完成后的检测器仍叫各模型`weights/original.pt`；这批初始化权重不能替代仍在续传的最终检测器权重。

```bash
python model_library/tools/verify_pretrained.py
```

`pretrained_weights_bundle.tar.gz`是原有传输备份包，迁移后完整保留，未重新打包。大文件不进Git；Git保留锁文件、五份映射和说明。训练从本地文件初始化，不自动联网下载。
