# 模型源码

> Git提交范围：源码、测试、当前训练配置、依赖锁与五个模型身份manifest。日志（包括其README）、权重、COCO输出、运行状态、历史记录/快照和本地服务器下载工具均不追踪；这些文件仍保存在本机。仅克隆Git不会包含50档实验交付，文中产物链接需要本地文件。

五套模型的模型定义、训练、推理、评测、剪枝及下载归档工具统一放在本目录。权重和实验数据不放入源码目录。

| 权重组 | 推理 | 训练 | 完整val | 配置 |
|---|---|---|---|---|
| vgg19_ssd P0–P9 | [infer.py](v1_vgg19_ssd/infer.py) | [train.py](v1_vgg19_ssd/train.py) | [validate.py](v1_vgg19_ssd/validate.py) | [train.yaml](../runtime/configs/v1_vgg19_ssd/train.yaml) |
| resnet50_ssd P0–P9 | [infer.py](v2_resnet50_ssd/infer.py) | [train.py](v2_resnet50_ssd/train.py) | [validate.py](v2_resnet50_ssd/validate.py) | [train.yaml](../runtime/configs/v2_resnet50_ssd/train.yaml) |
| yolo26_native P0–P9 | [infer.py](v3_yolo26_native/infer.py) | [train.py](v3_yolo26_native/train.py) | [validate.py](v3_yolo26_native/validate.py) | [train.yaml](../runtime/configs/v3_yolo26_native/train.yaml) |
| yolo26_mnv4 P0–P9 | [infer.py](v4_yolo26_mnv4/infer.py) | [train.py](v4_yolo26_mnv4/train.py) | [validate.py](v4_yolo26_mnv4/validate.py) | [train.yaml](../runtime/configs/v4_yolo26_mnv4/train.yaml) |
| yolo26_effv2s P0–P9 | [infer.py](v5_yolo26_effv2s/infer.py) | [train.py](v5_yolo26_effv2s/train.py) | [validate.py](v5_yolo26_effv2s/validate.py) | [train.yaml](../runtime/configs/v5_yolo26_effv2s/train.yaml) |

## 推理与依赖

从仓库根目录执行（把模型目录、图片和档位换成对应值）：

```bash
python model_library/sourcecode/v2_resnet50_ssd/infer.py --level 9 --image /absolute/path/image.jpg --device cpu --output model_library/logs/predictions/resnet_p09.json
```

`--level`支持0–9（默认0），输出JSON包含原图坐标、置信度、标签1。加载前核验统一清单SHA256，SSD剪枝档直接加载缩窄后的完整模块。CUDA可用`--device cuda:0`；本次实际验收为CPU FP32单图推理，不是重新跑val或TensorRT测试。

本地验收环境：Python3.11、torch2.8.0、torchvision0.23.0、ultralytics8.4.130、timm1.0.29。
依赖清单在 [runtime/configs/environment](../runtime/configs/environment/)。训练配方默认将新运行写入`model_library/logs/runs`，拒绝覆盖已有结果。

原始模型完整val入口为各组`validate.py`；物理剪枝模型使用 [tools/evaluate_pruned_candidate.py](tools/evaluate_pruned_candidate.py)，需指定`--model-id`、`--checkpoint`和`--sha256`，正式完整val需要GPU。

## 路径兼容和历史快照

导入仍使用`model_library.vision_models`、`model_library.tools`等稳定模块名；根目录`model_library/__init__.py`仅负责把包搜索路径指向sourcecode。这是旧PyTorch权重反序列化需要的兼容入口，不要移除或改写checkpoint。不要改用`model_library.sourcecode.*`重复导入同一类。

`snapshots/`仅保留参与历史实验审计的原源码快照，内容和SHA256不变，不作为当前执行入口。原位置是相对符号链接；运行旧实验应使用其完整环境/源代码归档。

已删除旧legacy/VGG项目和一次性SimpleGrid/smoke队列脚本；可从历史commit `5cecdc2` / `66e6c30`查阅。仍被当前数据工具和pickle使用的兼容模块保留。

[权重到推理入口映射](../pruning_models_final_20260831/models/README.md) · [整理清单](../runtime/layout_migration.json)

当前实验表通过`python model_library/sourcecode/tools/assemble_pruning_delivery.py`从已验证的统一50档清单生成；ResNet索引通过`finalize_resnet_reprune.py`更新，两者不再读取已删除的实验目录。历史训练/剪枝工具用于显式新实验，默认新实验位置为runtime/experiments/new_pruning_run。

## 根目录清理后的使用方式

视觉实现和测试全部位于本目录，根目录不再保留 `tests/`、`tools/` 桥接入口或 `tmp/` 上传包。回归测试从仓库根目录执行：

```bash
python -m pytest -q model_library/sourcecode/tests -o cache_dir=model_library/runtime/cache/pytest
```

训练仍需要 `model_library/runtime/configs/` 的配方、`runtime/models/` 的五份身份清单、`model_library/pretrained_weights/` 的初始化权重、`datasets/UA-DETRAC/` 数据及已安装的视觉依赖；`sourcecode` 是代码入口，不是包含所有资产的独立副本。根目录 PPO 调度代码和它的依赖保持原样。

框架缓存写入 `model_library/runtime/cache/`。YOLO V3 剪枝的历史探针图像哈希清单保存在 `runtime/records/data/train_files_sha256.json`，不再依赖临时目录；该历史流程还需显式提供原实验材料，不是新训练入口。

原根目录 `runs/` 中的实验日志和评测记录保存在 `model_library/logs/root_vision_runs/`，配置原文在 `runtime/configs/legacy/root_runs/`，PDF/XLSX 导出在 `runtime/exports/`。历史清单内的服务器路径不改写。
