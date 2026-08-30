# 初始化预训练权重

- 用途：ImageNet-1K EfficientNetV2-S backbone。
- 库内文件：[efficientnet_v2_s-dd5fe13b.pth](../../pretrained_weights/efficientnet_v2_s-dd5fe13b.pth)（本机真实文件；大型权重不提交Git）。
- 同目录便捷入口：`pretrained.pth`，指向上述同一文件，不重复占用空间。
- SHA-256：`dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74`。
- 文件大小：86721253 bytes。
- 来源及完整记录：[不可变锁文件](../../pretrained_weights.lock.json)，本次迁移前后均已校验。

这是**训练初始化权重**，不是本实验训练后的检测器。训练后的未剪枝、未量化原权重是 `original.pt`，对应说明在 [original.md](original.md)。请勿混用。重跑配置已指向模型库内预训练文件，原训练日志/config/provenance保持原文。
