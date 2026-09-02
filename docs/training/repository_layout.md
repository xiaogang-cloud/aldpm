# 当前模型库布局（2026-08-31）

视觉代码统一位于 [model_library/sourcecode](../../model_library/sourcecode/README.md)。根目录 `tests/` 的视觉回归测试已迁入 `sourcecode/tests/`；旧 `tools/` 桥接入口、`tmp/` 上传包和临时脚本已删除。训练不再依赖这些根目录文件夹。

| 目录 | 用途 |
|---|---|
| `model_library/sourcecode/` | 五套模型、训练、推理、评测、剪枝工具和视觉测试 |
| `model_library/runtime/configs/` | 当前训练配方、模型结构和环境依赖；历史配置位于 `legacy/` |
| `model_library/runtime/models/` | 五份模型身份清单及原模型证据 |
| `model_library/runtime/records/` | 历史溯源与剪枝探针哈希清单 |
| `model_library/runtime/cache/` | 框架与测试缓存 |
| `model_library/runtime/exports/` | 实验表 XLSX、PDF 等本地导出 |
| `model_library/pretrained_weights/` | 初始化权重及不可变锁文件 |
| `model_library/pruning_models_final_20260831/` | 统一 50 档权重及完整验证证据 |
| `model_library/logs/` | 训练、验证日志；原根目录实验记录位于 `root_vision_runs/` |
| `datasets/UA-DETRAC/` | 本地训练和验证数据，未删除 |
| `datasets/MIO-TCD/` | MIO-TCD Localization 下载包及解压后的原始/派生数据（当前按实际存在内容为准） |

所有本地数据集统一放在仓库根目录的 `datasets/` 下。代码和当前训练配置不得再直接引用旧的
根目录 `UA-DETRAC/` 或 `MIO-TCD/`；历史实验日志中的服务器绝对路径保留原样用于溯源。

`sourcecode` 包含当前全部视觉实现，但开始训练仍需要数据、初始化权重、配置、身份清单和视觉环境。入口为各组 `sourcecode/v*/train.py`，默认新结果写入 `model_library/logs/runs/`，拒绝覆盖已有结果。

`model_library/__init__.py` 保留旧 PyTorch checkpoint 所需的模块导入名，不可删除。历史源码快照保留原始字节，仅供溯源；旧清单里的服务器/实验路径不改写。当前视觉路径解析会把历史根目录 `runs/` 映射到日志归档。

根目录 PPO 代码、`models/`、`deploy/`、`utils/`、调度 JSON 和 `requirements.txt` 属于强化学习项目，本轮未改动，并进行了逐文件 SHA256 对比。

Git 只追踪源码、视觉测试、当前配置、依赖锁和必要的小型身份元数据。权重、数据集、日志、历史记录、缓存和导出均保留本机但不追踪。清理明细见本地 `model_library/runtime/root_vision_cleanup.json`。
