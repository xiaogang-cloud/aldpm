# 运行配置与记录

> Git提交范围：源码、测试、当前训练配置、依赖锁与五个模型身份manifest。日志（包括其README）、权重、COCO输出、运行状态、历史记录/快照和本地服务器下载工具均不追踪；这些文件仍保存在本机。仅克隆Git不会包含50档实验交付，文中产物链接需要本地文件。

[current_resnet_models.json](current_resnet_models.json) 与 [current_yolo_models.json](current_yolo_models.json) 保留当前有效权重版本和清单位置，供程序及溯源使用。索引内容未改：不以 `model_library/` 开头的模型路径仍以模型库根目录为基准，不以本runtime目录为基准。

- `configs/v1_*`至`v5_*`：当前训练配方；V4/V5的`configs/`中存放模型结构YAML。
- `configs/environment/`：依赖清单和GPU批量策略。
- `configs/legacy/configs/`：历史训练/smoke配方原文，仅供追溯，不是当前执行入口。
- `records/`：归档的原服务器配置、实际执行策略和环境锁文件；保持原始SHA256，旧证据路径以相对链接兼容。
- `cache/`：推理框架缓存，Git忽略。
- [layout_migration.json](layout_migration.json)：649份文件的搬迁映射、原SHA256及31份废弃文件清单。

模型权重和COCO结果仍在其交付目录；配置迁移不修改历史评测数据。新训练需要用当前`configs/v*/train.yaml`，不要直接运行服务器路径快照。

源码入口见[sourcecode](../sourcecode/README.md)，日志见[logs](../logs/README.md)。

[整理验收：369份权重/评测文件哈希、50档单图推理与84项测试](layout_verification.json)。

顶层v1至v5目录已移除；重复原始权重改为统一P0的链接，独有记录保存在[原模型溯源目录](models/README.md)。删除后50档单图推理及84项测试再次通过。

`records/completed_experiments/`仅保留第一轮剪枝及ResNet V2的必要来源JSON；两处原实验目录及旧模型/中间大数据已删除。见[清理记录](completed_experiment_cleanup.json)。

YOLO V2/V3的必要来源记录也位于`records/completed_experiments/`；原实验目录已删除。当前YOLO索引指向统一交付清单并筛选三组YOLO，共30档。见[YOLO清理记录](yolo_completed_experiment_cleanup.json)。

根目录视觉临时目录已清理：探针图像哈希清单位于 `records/data/`，历史运行配置位于 `configs/legacy/root_runs/`，实验表导出位于 `exports/`。迁移与删除明细见 [root_vision_cleanup.json](root_vision_cleanup.json)。
