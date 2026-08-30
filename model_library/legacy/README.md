# 历史视觉代码归档

此目录保留旧 SimpleGrid/VGG 项目、历史 smoke 配置和2026-08-30临时队列脚本，不属于当前五套正式模型入口。迁移前全部受Git提交保护（master `5cecdc2` / dev `66e6c30`），没有删除历史训练数据或权重。

- `vgg-19/`：历史迁入项目，包含旧剪枝/量化和SimpleGrid相关代码；不能用于加载新SSD checkpoint。
- `configs/`：历史正式/smoke/失败尝试配置，保留原文和旧路径供审计；当前入口用 `model_library/v*/train.yaml`。
- `model_library/tools/`：旧SimpleGrid训练/评测、一次性GPU/DDP smoke和队列启动脚本。它们是历史快照，依赖迁移前目录，不应直接执行；需要复现实验时在备份commit的独立工作区运行。

当前可执行入口、真实训练日志及选定原权重见 `model_library/` 和 `docs/training/`。根目录PPO训练/推理/部署仍是ALDPM调度主项目，不属于待删除的视觉实验脏代码。
