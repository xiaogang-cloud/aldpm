# 当前模型库布局（2026-08-31）

现行入口为[model_library/sourcecode](../../model_library/sourcecode/README.md)，训练/模型配置为[runtime](../../model_library/runtime/README.md)，日志为[logs](../../model_library/logs/README.md)。权重及COCO证据保留原交付路径。旧legacy代码已按用户要求清理，历史配方原文保留在runtime/configs/legacy。

日志/历史配置及审计源码快照通过相对链接保留旧路径。原权重字节不变，旧pickle导入名由model_library/__init__.py映射到sourcecode。搬迁文件及原SHA256见[清单](../../model_library/runtime/layout_migration.json)。Git忽略大数据、权重、运行输出和日志，不忽略当前源码和训练配置。

以下是前次整理记录，仅供历史追溯，旧目录不再作为执行入口。

# 目录整理与回退

## 第二次收口：预训练资产与根目录视觉代码

清理前新增检查点`6792cb7`。五份初始化权重、原始压缩包及不可变锁文件已移到`model_library/`；每个模型有`weights/pretrained.md/json`及本地文件链接。迁移不改变权重字节，所有哈希已复核。

根目录原`vision_models`、`vision_data`、`vision_eval`、`vision_training`以及视觉工具实现均已迁入模型库；历史代码在`model_library/legacy`，环境清单在`model_library/environment`。只剩`tools/`下两个短下载桥接脚本供现有nohup/定时监控使用，不能在续传期间直接删除。

代码导入与相对路径已更新；原实验`training/`及provenance不改写，保留原训练位置/源码哈希。当前重跑会生成新路径和新的源码溯源，不应拿新目录对旧checkpoint做原地resume。

2026-08-30先保存，再整理：

- `dev`备份：`66e6c30`，包含当时未提交的SSD/AMP修复、配置及五组实验文档。
- `master`清理前合并基线：`5cecdc2`，保留master原有历史及全部dev工作。
- 最终工作在`master`，未推送远端；五个历史实验分支保持原样。

安全查阅备份可用 `git show 5cecdc2:<路径>`；要运行旧布局，在新的独立worktree检出该commit，不在当前目录做hard reset。后续整理提交可单独revert，先检查未提交改动。

## 当前布局

- `model_library/v1_*` 至 `v5_*`：五模型交付与入口。
- `docs/training/`：训练文档和唯一正式实验记录；`docs/实验记录表.md`只保留跳转。
- `model_library/legacy/`：旧VGG/SimpleGrid代码、历史配置、smoke与一次性队列，不作为现行入口。
- `model_library/sourcecode/vision_models/`：SSD共享实现及YOLO历史模块兼容层。
- `model_library/sourcecode/vision_data/`、`model_library/sourcecode/vision_eval/`、`model_library/sourcecode/vision_training/`、`model_library/sourcecode/tools/`：共享数据、评分、训练与归档工具，保留单一实现。
- 根目录PPO代码、`models/`、`deploy/`、`utils/`：调度主项目，未按“视觉脏代码”误删。
- `runs/`：保留下载和实验原始记录。2026-08-31五组文件全部核验后，旧`trained_weights/`按用户要求移到废纸篓；模型库权重为硬链接而非软链接，保留完好。下载工具改为直接写入模型库，历史清单的旧路径仅作溯源。

Git只收源码、小型元数据、原始逐轮日志与说明；不加入GB级数据、checkpoint、未完成片段或大型预测JSON。历史未跟踪数据只迁移归档，不清空。数据库式run ID和原服务器路径作为历史溯源保留，不伪装成新运行。

## 源码合并核对

V3/V4/V5模型来自对应实验分支；合并前五个模型/registry文件的SHA-256与服务器完全一致。此次为新目录调整导入与配置定位，源码字节可能改变，但模型计算逻辑未改。历史provenance中的哈希仍描述当时训练源码，不是当前整理版。兼容模块显式保留历史registry中的`_TorchVisionShell`，确保旧pickle符号仍能查到。

合并源码不代表缺失权重已经下载完成，也不代表YOLO新环境已加载验证；最终验收必须分别报告源码测试、文件SHA与实际加载状态。
