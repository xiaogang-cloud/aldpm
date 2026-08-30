# 初始化预训练权重

- 用途：ImageNet-1K ResNet-50 backbone。
- 库内文件：[resnet50-11ad3fa6.pth](../../pretrained_weights/resnet50-11ad3fa6.pth)（本机真实文件；大型权重不提交Git）。
- 同目录便捷入口：`pretrained.pth`，指向上述同一文件，不重复占用空间。
- SHA-256：`11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`。
- 文件大小：102540417 bytes。
- 来源及完整记录：[不可变锁文件](../../pretrained_weights.lock.json)，本次迁移前后均已校验。

这是**训练初始化权重**，不是本实验训练后的检测器。训练后的未剪枝、未量化原权重是 `original.pt`，对应说明在 [original.md](original.md)。请勿混用。重跑配置已指向模型库内预训练文件，原训练日志/config/provenance保持原文。
