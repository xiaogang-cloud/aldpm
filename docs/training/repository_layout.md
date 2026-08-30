# 目录整理与回退

2026-08-30先保存，再整理：

- `dev`备份：`66e6c30`，包含当时未提交的SSD/AMP修复、配置及五组实验文档。
- `master`清理前合并基线：`5cecdc2`，保留master原有历史及全部dev工作。
- 最终工作在`master`，未推送远端；五个历史实验分支保持原样。

安全查阅备份可用 `git show 5cecdc2:<路径>`；要运行旧布局，在新的独立worktree检出该commit，不在当前目录做hard reset。后续整理提交可单独revert，先检查未提交改动。

## 当前布局

- `model_library/v1_*` 至 `v5_*`：五模型交付与入口。
- `docs/training/`：训练文档和唯一正式实验记录；`docs/实验记录表.md`只保留跳转。
- `archive/vision_legacy/`：旧VGG/SimpleGrid代码、历史配置、smoke与一次性队列，不作为现行入口。
- `vision_models/`：SSD共享实现及YOLO历史模块兼容层。
- `vision_data/`、`vision_eval/`、`vision_training/`、`tools/`：共享数据、评分、训练与归档工具，保留单一实现。
- 根目录PPO代码、`models/`、`deploy/`、`utils/`：调度主项目，未按“视觉脏代码”误删。
- `trained_weights/`、`runs/`：暂时保留既有下载路径、权重与原始记录，防止断点续传失效；校验后同步到模型库。

Git只收源码、小型元数据、原始逐轮日志与说明；不加入GB级数据、checkpoint、未完成片段或大型预测JSON。历史未跟踪数据只迁移归档，不清空。数据库式run ID和原服务器路径作为历史溯源保留，不伪装成新运行。

## 源码合并核对

V3/V4/V5模型来自对应实验分支；合并前五个模型/registry文件的SHA-256与服务器完全一致。仅为新目录调整局部导入与配置定位，注册实现未改变。V1/V2共享经典SSD源码保持原哈希。兼容模块显式保留历史registry中的`_TorchVisionShell`，确保旧pickle符号仍能查到。

合并源码不代表缺失权重已经下载完成，也不代表YOLO新环境已加载验证；最终验收必须分别报告源码测试、文件SHA与实际加载状态。
