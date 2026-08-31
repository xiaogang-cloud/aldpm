# 五套视觉模型库

> Git提交范围：源码、测试、当前训练配置、依赖锁与五个模型身份manifest。日志（包括其README）、权重、COCO输出、运行状态、历史记录/快照和本地服务器下载工具均不追踪；这些文件仍保存在本机。仅克隆Git不会包含50档实验交付，文中产物链接需要本地文件。

[当前50份权重及各组推理脚本](pruning_models_final_20260831/models/README.md) · [根目录实验数据](../实验数据.md)

每组P0–P9：VGG19原版本、ResNet50 V2无微调重剪、三组YOLO V3。原始权重和完整val证据均已落到本地。旧版ResNet统一交付副本已删除，当前统一目录严格保留50份权重。

| 目录 | 内容 |
|---|---|
| [sourcecode/](sourcecode/README.md) | 五套模型、推理/训练/评测/剪枝、数据与归档工具；必要的旧pickle兼容代码 |
| [runtime/](runtime/README.md) | 训练和模型配置、环境依赖、历史配置快照、搬迁清单 |
| [logs/](logs/README.md) | 训练/验证/剪枝/同步日志和本次推理检查输出 |
| [pruning_models_final_20260831/](pruning_models_final_20260831/README.md) | 当前50份权重、完整val结果和来源清单 |
| `runtime/models/v1_*`至`v5_*` | 原始manifest、独有评测与溯源记录；权重链接到统一P0 |
| [pretrained_weights/](pretrained_weights/README.md) | 初始化预训练权重，与训练后的original.pt区分 |
| `runtime/records/completed_experiments/` | 已清理实验的必要来源清单；当前权重与完整val只从统一交付读取 |

代码已集中到sourcecode；60份配置和487份日志已归位，31份不再使用的旧VGG/SimpleGrid/一次性脚本已移除。原有证据路径通过相对链接兼容，避免破坏哈希清单。根目录只保留必要的Python包兼容入口`__init__.py`，它保证旧权重中的模块名仍可加载。

## 五套模型

| 模型 | 原始档案 | 推理入口（P0–P9） |
|---|---|---|
| vgg19_ssd | [V1](runtime/models/v1_vgg19_ssd/README.md) | [infer.py](sourcecode/v1_vgg19_ssd/infer.py) |
| resnet50_ssd | [V2](runtime/models/v2_resnet50_ssd/README.md) | [infer.py](sourcecode/v2_resnet50_ssd/infer.py) |
| yolo26_native | [V3](runtime/models/v3_yolo26_native/README.md) | [infer.py](sourcecode/v3_yolo26_native/infer.py) |
| yolo26_mnv4 | [V4](runtime/models/v4_yolo26_mnv4/README.md) | [infer.py](sourcecode/v4_yolo26_mnv4/infer.py) |
| yolo26_effv2s | [V5](runtime/models/v5_yolo26_effv2s/README.md) | [infer.py](sourcecode/v5_yolo26_effv2s/infer.py) |

## 使用

```bash
python model_library/sourcecode/v2_resnet50_ssd/infer.py --level 9 --image /absolute/path/image.jpg --device cpu --output model_library/logs/predictions/resnet_p09.json
python model_library/sourcecode/tools/sync_model_library.py --check-only
```

五套模型共50档已通过搬迁后的CPU单图推理及权重SHA256检查。单图输出用于加载验收，不能替代完整COCO指标；本次未重新训练或跑完整val，也没有改写权重和根目录实验数据。

Git跟踪源码、配置、Markdown和小型清单；权重、数据集、大型COCO JSON、缓存、临时下载与日志只保留本地。不要以Git仓库代替完整模型备份。

[训练说明](../docs/training/README.md) · [安装与复现](../docs/training/reproduce.md) · [目录调整说明](../docs/training/repository_layout.md) · [文件搬迁清单](runtime/layout_migration.json)

整理验收：[369份权重/评测文件哈希、50档单图推理与84项测试](runtime/layout_verification.json)。

顶层v1至v5目录已移除；重复原始权重改为统一P0的链接，独有记录保存在[原模型溯源目录](runtime/models/README.md)。删除后50档单图推理及84项测试再次通过。

当前版本索引：[ResNet](runtime/current_resnet_models.json) · [YOLO](runtime/current_yolo_models.json)；初始化权重锁文件位于[pretrained_weights](pretrained_weights/pretrained_weights.lock.json)。

第一轮剪枝和ResNet V2原实验目录已按要求删除（包括临时迁移到runtime/experiments的副本）。必要来源JSON与源码快照保留，旧版模型和中间大数据不再保留。当前交付清单中的source路径仅作历史追溯，加载和报表使用checkpoint/artifacts路径。

YOLO V2/V3原实验目录也已清理。当前五组P0–P9全部从统一交付加载；ResNet与YOLO机器索引均在runtime中，指向同一统一交付。必要历史来源JSON、源码快照和日志单独保留，不再保存已清理的实验权重及中间大数据。
