# MIO-TCD 二分类检测实验数据

记录日期：2026-09-01，最后更新：2026-09-02。本文只记录 MIO-TCD Localization 第二数据集实验；第一数据集 UA-DETRAC 的原始模型和剪枝结果完整保留在 [实验数据-DETRAC.md](实验数据-DETRAC.md)。

## 1. 数据与统一口径

- 任务：`car` 与 `other_motor_vehicle` 两类目标检测。
- `other_motor_vehicle` 包含 articulated truck、bus、motorcycle、motorized vehicle、pickup、single unit truck 和 work van。
- 固定划分：train 88,000 张，validation 22,000 张，seed `20260901`。
- 固定 validation：67,647 个 GT box；官方 test 不参与训练、模型选择或本文指标。
- SSD 输入 416 × 416；YOLO 输入 640 × 640。
- 正式指标由共享 COCO evaluator 生成，IoU `0.50:0.95`，`maxDets=100`；本文不填训练期内部指标。
- 硬件：2 × NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB；一个模型使用一张 GPU，非 DDP。

## 2. 完整 COCO validation 总表

| 模型/权重 | AP50 | AP50:95 | AP75 | AP_small | AP_medium | AP_large | AR_max1 | AR_max10 | AR_max100 | AR_small | AR_medium | AR_large | images | ground_truth_boxes | detections | 完整结果 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [ResNet50-SSD best.pt](../model_library/logs/miotcd_binary/resnet50_ssd/best.pt) | 0.8633812527 | 0.6078524716 | 0.6831575481 | 0.3345417352 | 0.6259051918 | 0.8365013859 | 0.3763783471 | 0.6804964118 | 0.7004705272 | 0.5264922883 | 0.7236367848 | 0.8871463228 | 22000 | 67647 | 1850079 | [validation](../model_library/logs/miotcd_binary/resnet50_ssd/validation_coco_best_epoch13/) |
| [VGG19-SSD `best.pt`（训练 epoch 24）](../model_library/logs/miotcd_binary/vgg19_ssd/best.pt) | 0.8512810393 | 0.5856008070 | 0.6594354664 | 0.3266755340 | 0.6010867399 | 0.8102482466 | 0.3648953749 | 0.6595194698 | 0.6808876689 | 0.5183191678 | 0.7006721599 | 0.8586464748 | 22000 | 67647 | 2141645 | [validation](../model_library/logs/miotcd_binary/vgg19_ssd/validation_coco_best_after_epoch24_stop/) |
| [YOLO26 Native `best.pt`（训练 epoch 23）](../model_library/logs/miotcd_binary/yolo26_native/weights/best.pt) | 0.9298822857 | 0.7250024120 | 0.8216441807 | 0.4793685414 | 0.7511276376 | 0.9140500501 | 0.4220474874 | 0.7733585414 | 0.7914099219 | 0.6408672750 | 0.8152680286 | 0.9451630819 | 22000 | 67647 | 288039 | [validation](../model_library/logs/miotcd_binary/yolo26_native/validation_coco_best_after_epoch23_stop/) |
| [YOLO26 MobileNetV4 `best.pt`（训练 30 epochs）](../model_library/logs/miotcd_binary/yolo26_mnv4/weights/best.pt) | 0.9246384181 | 0.7144746722 | 0.8084477026 | 0.4659260559 | 0.7398916102 | 0.9080912150 | 0.4181967242 | 0.7632484270 | 0.7822760865 | 0.6275552247 | 0.8068250496 | 0.9402682586 | 22000 | 67647 | 310037 | [validation](../model_library/logs/miotcd_binary/yolo26_mnv4/validation_coco_best/) |
| [YOLO26 EfficientNetV2-S `best.pt`（训练 epoch 21）](../model_library/logs/miotcd_binary/yolo26_effv2s/weights/best.pt) | 0.9271231693 | 0.7181475303 | 0.8125668074 | 0.4696774825 | 0.7451220568 | 0.9091791625 | 0.4207633917 | 0.7657281394 | 0.7833522428 | 0.6279351150 | 0.8076647224 | 0.9425196300 | 22000 | 67647 | 303407 | [validation](../model_library/logs/miotcd_binary/yolo26_effv2s/validation_coco_best/) |

本表只收录已经生成完整 `metrics.json`、`ground_truth.coco.json`、`detections.coco.json` 和 `performance.json` 的正式结果。五个模型均已完成固定 COCO validation。

## 3. ResNet50-SSD

训练计划为 30 轮，实际完成 18 轮，用户在第 19 轮停止。最终使用训练器选出的 epoch-13 `best.pt` 执行完整 COCO validation。

| 指标 | 数值 |
|---|---:|
| AP50:95 | 0.6078524716 |
| AP50 | 0.8633812527 |
| AP75 | 0.6831575481 |
| AP small / medium / large | 0.3345417352 / 0.6259051918 / 0.8365013859 |
| AR1 / AR10 / AR100 | 0.3763783471 / 0.6804964118 / 0.7004705272 |
| AR small / medium / large | 0.5264922883 / 0.7236367848 / 0.8871463228 |
| detections | 1,850,079 |

本地完整结果：[ResNet50-SSD 归档](../model_library/logs/miotcd_binary/resnet50_ssd/)。文件大小和 SHA-256 索引：[manifest.json](../model_library/runtime/records/completed_experiments/miotcd_binary_20260901/resnet50_ssd_epoch13/manifest.json)。

## 4. VGG19-SSD

训练在第 24 轮完整落盘后停止。训练器保存的 `best.pt` 对应训练 epoch 24，checkpoint 内部 epoch 字段为 23；正式数值仅取自该 checkpoint 的完整 COCO validation。

| 指标 | 数值 |
|---|---:|
| AP50:95 | 0.5856008070 |
| AP50 | 0.8512810393 |
| AP75 | 0.6594354664 |
| AP small / medium / large | 0.3266755340 / 0.6010867399 / 0.8102482466 |
| AR1 / AR10 / AR100 | 0.3648953749 / 0.6595194698 / 0.6808876689 |
| AR small / medium / large | 0.5183191678 / 0.7006721599 / 0.8586464748 |
| detections | 2,141,645 |

本地完整 validation：[VGG19-SSD validation](../model_library/logs/miotcd_binary/vgg19_ssd/validation_coco_best_after_epoch24_stop/)。四个 JSON 已与服务器逐项核对 SHA-256。

## 5. YOLO26 Native

第 23 轮完成后按用户要求停止。正式结果使用训练器选出的 `best.pt`，并在固定 MIO-TCD validation 上重新评测；本文不记录训练期内部 mAP。

| 指标 | 数值 |
|---|---:|
| AP50:95 | 0.7250024120 |
| AP50 | 0.9298822857 |
| AP75 | 0.8216441807 |
| AP small / medium / large | 0.4793685414 / 0.7511276376 / 0.9140500501 |
| AR1 / AR10 / AR100 | 0.4220474874 / 0.7733585414 / 0.7914099219 |
| AR small / medium / large | 0.6408672750 / 0.8152680286 / 0.9451630819 |
| detections | 288,039 |

本地完整归档：[YOLO26 Native](../model_library/logs/miotcd_binary/yolo26_native/)，包含 `weights/best.pt` 和四份正式 validation JSON。

## 6. YOLO26 MobileNetV4

训练计划 30 轮并正常完成，正式数值仅取自训练器选出的 `best.pt` 在固定 MIO-TCD validation 上运行的完整 COCO validation。

| 指标 | 数值 |
|---|---:|
| AP50:95 | 0.7144746722 |
| AP50 | 0.9246384181 |
| AP75 | 0.8084477026 |
| AP small / medium / large | 0.4659260559 / 0.7398916102 / 0.9080912150 |
| AR1 / AR10 / AR100 | 0.4181967242 / 0.7632484270 / 0.7822760865 |
| AR small / medium / large | 0.6275552247 / 0.8068250496 / 0.9402682586 |
| images / ground-truth boxes | 22,000 / 67,647 |
| detections | 310,037 |

本地完整归档：[YOLO26 MobileNetV4](../model_library/logs/miotcd_binary/yolo26_mnv4/)，包含 `weights/best.pt` 和四份正式 validation JSON。

## 7. YOLO26 EfficientNetV2-S

原实例在第 22 轮中途停止；复制实例后确认 `results.csv` 已完整记录 21 轮，`last.pt` 对应第 21 个完整 epoch。最近数轮训练损失与验证损失同步下降，没有明确过拟合；mAP 提升已进入平台期。按用户要求停止重新开始但未完成的第 22 轮，正式数值仅取自训练器选出的 `best.pt` 在固定 MIO-TCD validation 上运行的完整 COCO validation。

| 指标 | 数值 |
|---|---:|
| AP50:95 | 0.7181475303 |
| AP50 | 0.9271231693 |
| AP75 | 0.8125668074 |
| AP small / medium / large | 0.4696774825 / 0.7451220568 / 0.9091791625 |
| AR1 / AR10 / AR100 | 0.4207633917 / 0.7657281394 / 0.7833522428 |
| AR small / medium / large | 0.6279351150 / 0.8076647224 / 0.9425196300 |
| images / ground-truth boxes | 22,000 / 67,647 |
| detections | 303,407 |

本地完整归档：[EfficientNetV2-S](../model_library/logs/miotcd_binary/yolo26_effv2s/)，包含 `weights/best.pt` 和四份正式 validation JSON。

## 8. 五组剪枝模型完整 COCO validation

共五张表，每组一张；每组 P00–P09 共 10 档。P00 是原始模型的字节一致副本，P01–P09 是无微调、无 BN 重校准的结构化物理剪枝模型。

共 50 档：5 个原始副本和 45 个剪枝模型。每档均使用固定 MIO-TCD validation 的 22,000 张图像、67,647 个 GT box 运行共享 COCO evaluator；官方 test 未使用，本文不填 probe 或训练期临时指标。

五组 P09 的 AP50:95 均高于 0.20。EfficientNetV2-S 的 P01 与 P02 因结构化剪枝粒度限制具有相同 MAC，本文保留真实档位、权重哈希和正式 COCO 结果，不伪造剪枝率。

[全部模型与验证文件](../model_library/pruning_models_MIO-TCD/README.md) · [来源及 SHA-256 清单](../model_library/pruning_models_MIO-TCD/manifest.json)

### 8.1 VGG19 + SSD

| 模型/权重 | AP50 | AP50:95 | AP75 | AP_small | AP_medium | AP_large | AR_max1 | AR_max10 | AR_max100 | AR_small | AR_medium | AR_large | images | ground_truth_boxes | detections | 参数量 | GMAC | MAC降幅 | 输入尺寸 | 验证batch | 精度标注 | 完整记录 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| [VGG19 + SSD P00](../model_library/pruning_models_MIO-TCD/models/vgg19_ssd__p00__original.pt) | 0.8512810393 | 0.5856008070 | 0.6594354664 | 0.3266755340 | 0.6010867399 | 0.8102482466 | 0.3648953749 | 0.6595194698 | 0.6808876689 | 0.5183191678 | 0.7006721599 | 0.8586464748 | 22000 | 67647 | 2141645 | 20,347,028 | 67.567639 | 0.00% | 416 | 32 | 原始权重副本；完整 val | [JSON](../model_library/pruning_models_MIO-TCD/validation/vgg19_ssd__p00/record.json) |
| [VGG19 + SSD P01](../model_library/pruning_models_MIO-TCD/models/vgg19_ssd__p01__pruned.pt) | 0.8508766631 | 0.5851889105 | 0.6596122732 | 0.3262032830 | 0.6009004596 | 0.8101795381 | 0.3648934259 | 0.6593080893 | 0.6806926044 | 0.5180907272 | 0.7004316439 | 0.8587063856 | 22000 | 67647 | 2164346 | 20,144,796 | 64.932342 | 3.90% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/vgg19_ssd__p01/record.json) |
| [VGG19 + SSD P02](../model_library/pruning_models_MIO-TCD/models/vgg19_ssd__p02__pruned.pt) | 0.8452598165 | 0.5772773180 | 0.6475574078 | 0.3183475529 | 0.5896606102 | 0.8079957442 | 0.3624905805 | 0.6517709255 | 0.6737026039 | 0.5091008785 | 0.6918134092 | 0.8565388648 | 22000 | 67647 | 2199970 | 19,120,180 | 56.952470 | 15.71% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/vgg19_ssd__p02/record.json) |
| [VGG19 + SSD P03](../model_library/pruning_models_MIO-TCD/models/vgg19_ssd__p03__pruned.pt) | 0.8260094376 | 0.5576815107 | 0.6217213939 | 0.3021582931 | 0.5683562236 | 0.7950315612 | 0.3531574510 | 0.6381497803 | 0.6615080366 | 0.4941394753 | 0.6798959079 | 0.8467803392 | 22000 | 67647 | 2200000 | 18,041,164 | 51.437348 | 23.87% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/vgg19_ssd__p03/record.json) |
| [VGG19 + SSD P04](../model_library/pruning_models_MIO-TCD/models/vgg19_ssd__p04__pruned.pt) | 0.8106228937 | 0.5405916617 | 0.6059824028 | 0.2946059342 | 0.5426489219 | 0.7784677847 | 0.3444588263 | 0.6249975453 | 0.6493352859 | 0.4911520276 | 0.6632734965 | 0.8301836651 | 22000 | 67647 | 2200000 | 16,507,076 | 46.295638 | 31.48% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/vgg19_ssd__p04/record.json) |
| [VGG19 + SSD P05](../model_library/pruning_models_MIO-TCD/models/vgg19_ssd__p05__pruned.pt) | 0.7847807943 | 0.5117460289 | 0.5706239680 | 0.2824084847 | 0.5069095034 | 0.7492628085 | 0.3300122767 | 0.6042661544 | 0.6314118866 | 0.4804008776 | 0.6424223718 | 0.8085619166 | 22000 | 67647 | 2200000 | 13,444,932 | 40.999541 | 39.32% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/vgg19_ssd__p05/record.json) |
| [VGG19 + SSD P06](../model_library/pruning_models_MIO-TCD/models/vgg19_ssd__p06__pruned.pt) | 0.7060594735 | 0.4510097645 | 0.4991539690 | 0.2519069177 | 0.4575035037 | 0.6891913657 | 0.3037447066 | 0.5681956475 | 0.5985331682 | 0.4507535376 | 0.6048859623 | 0.7795148676 | 22000 | 67647 | 2200000 | 12,356,132 | 38.256776 | 43.38% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/vgg19_ssd__p06/record.json) |
| [VGG19 + SSD P07](../model_library/pruning_models_MIO-TCD/models/vgg19_ssd__p07__pruned.pt) | 0.6664298262 | 0.4167351517 | 0.4558857658 | 0.2346625893 | 0.4292394485 | 0.6488646828 | 0.2869168291 | 0.5458063807 | 0.5783562614 | 0.4313554998 | 0.5865356843 | 0.7560538338 | 22000 | 67647 | 2200000 | 11,313,988 | 35.574754 | 47.35% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/vgg19_ssd__p07/record.json) |
| [VGG19 + SSD P08](../model_library/pruning_models_MIO-TCD/models/vgg19_ssd__p08__pruned.pt) | 0.6358246037 | 0.3870434820 | 0.4198292319 | 0.2255240660 | 0.3974741703 | 0.6102452570 | 0.2719112710 | 0.5251932398 | 0.5596927657 | 0.4212065369 | 0.5649129212 | 0.7287024588 | 22000 | 67647 | 2200000 | 9,935,644 | 33.105478 | 51.00% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/vgg19_ssd__p08/record.json) |
| [VGG19 + SSD P09](../model_library/pruning_models_MIO-TCD/models/vgg19_ssd__p09__pruned.pt) | 0.5170039682 | 0.3037572758 | 0.3254291368 | 0.1415608049 | 0.2994515369 | 0.5357139529 | 0.2301712861 | 0.4529281601 | 0.4988679275 | 0.3499940058 | 0.5043330423 | 0.6805277720 | 22000 | 67647 | 2200000 | 9,224,412 | 30.672705 | 54.60% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/vgg19_ssd__p09/record.json) |

### 8.2 ResNet50 + SSD

| 模型/权重 | AP50 | AP50:95 | AP75 | AP_small | AP_medium | AP_large | AR_max1 | AR_max10 | AR_max100 | AR_small | AR_medium | AR_large | images | ground_truth_boxes | detections | 参数量 | GMAC | MAC降幅 | 输入尺寸 | 验证batch | 精度标注 | 完整记录 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| [ResNet50 + SSD P00](../model_library/pruning_models_MIO-TCD/models/resnet50_ssd__p00__original.pt) | 0.8633812527 | 0.6078524716 | 0.6831575481 | 0.3345417352 | 0.6259051918 | 0.8365013859 | 0.3763783471 | 0.6804964118 | 0.7004705272 | 0.5264922883 | 0.7236367848 | 0.8871463228 | 22000 | 67647 | 1850079 | 24,411,284 | 14.706991 | 0.00% | 416 | 32 | 原始权重副本；完整 val | [JSON](../model_library/pruning_models_MIO-TCD/validation/resnet50_ssd__p00/record.json) |
| [ResNet50 + SSD P01](../model_library/pruning_models_MIO-TCD/models/resnet50_ssd__p01__pruned.pt) | 0.8617677858 | 0.6071501292 | 0.6815717361 | 0.3327027457 | 0.6251221124 | 0.8361836636 | 0.3758001895 | 0.6797117755 | 0.7000397222 | 0.5254805245 | 0.7237178298 | 0.8866686839 | 22000 | 67647 | 1935136 | 24,378,516 | 14.461252 | 1.67% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/resnet50_ssd__p01/record.json) |
| [ResNet50 + SSD P02](../model_library/pruning_models_MIO-TCD/models/resnet50_ssd__p02__pruned.pt) | 0.8480087114 | 0.5910075749 | 0.6614583554 | 0.3146515367 | 0.6055906764 | 0.8301791712 | 0.3694588548 | 0.6688462163 | 0.6899466487 | 0.5130709799 | 0.7131453908 | 0.8805186171 | 22000 | 67647 | 2022646 | 24,270,756 | 13.931527 | 5.27% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/resnet50_ssd__p02/record.json) |
| [ResNet50 + SSD P03](../model_library/pruning_models_MIO-TCD/models/resnet50_ssd__p03__pruned.pt) | 0.8393325388 | 0.5819084461 | 0.6497790407 | 0.3057874777 | 0.5958589076 | 0.8240507504 | 0.3652988538 | 0.6614071143 | 0.6830448827 | 0.5038662361 | 0.7060672297 | 0.8765385719 | 22000 | 67647 | 2008557 | 23,736,260 | 13.235236 | 10.01% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/resnet50_ssd__p03/record.json) |
| [ResNet50 + SSD P04](../model_library/pruning_models_MIO-TCD/models/resnet50_ssd__p04__pruned.pt) | 0.8280806456 | 0.5733510798 | 0.6399658290 | 0.3007466677 | 0.5846956250 | 0.8190401409 | 0.3615128313 | 0.6568455355 | 0.6793219557 | 0.5004260925 | 0.7014552931 | 0.8738882733 | 22000 | 67647 | 2165326 | 23,154,996 | 12.737181 | 13.39% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/resnet50_ssd__p04/record.json) |
| [ResNet50 + SSD P05](../model_library/pruning_models_MIO-TCD/models/resnet50_ssd__p05__pruned.pt) | 0.8063357055 | 0.5475640339 | 0.6065322166 | 0.2810089181 | 0.5536977979 | 0.7992162844 | 0.3499131496 | 0.6372689377 | 0.6622932017 | 0.4858385010 | 0.6821615873 | 0.8586527579 | 22000 | 67647 | 2190314 | 22,952,468 | 12.489408 | 15.08% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/resnet50_ssd__p05/record.json) |
| [ResNet50 + SSD P06](../model_library/pruning_models_MIO-TCD/models/resnet50_ssd__p06__pruned.pt) | 0.7948600888 | 0.5388904711 | 0.5972490049 | 0.2786228422 | 0.5428947732 | 0.7931373205 | 0.3464905219 | 0.6330776991 | 0.6587499919 | 0.4812834661 | 0.6789325965 | 0.8560452613 | 22000 | 67647 | 2190569 | 20,776,516 | 11.761459 | 20.03% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/resnet50_ssd__p06/record.json) |
| [ResNet50 + SSD P07](../model_library/pruning_models_MIO-TCD/models/resnet50_ssd__p07__pruned.pt) | 0.7804660176 | 0.5296864085 | 0.5872883013 | 0.2783089707 | 0.5374224140 | 0.7853401175 | 0.3417659940 | 0.6301736189 | 0.6567491391 | 0.4806302767 | 0.6761075734 | 0.8535104688 | 22000 | 67647 | 2192192 | 17,395,860 | 11.020639 | 25.07% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/resnet50_ssd__p07/record.json) |
| [ResNet50 + SSD P08](../model_library/pruning_models_MIO-TCD/models/resnet50_ssd__p08__pruned.pt) | 0.7674656260 | 0.5184639593 | 0.5737042168 | 0.2724105616 | 0.5208370411 | 0.7810032015 | 0.3366883754 | 0.6217780266 | 0.6498323139 | 0.4728179707 | 0.6664990409 | 0.8522366530 | 22000 | 67647 | 2191464 | 16,784,180 | 10.730381 | 27.04% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/resnet50_ssd__p08/record.json) |
| [ResNet50 + SSD P09](../model_library/pruning_models_MIO-TCD/models/resnet50_ssd__p09__pruned.pt) | 0.7504034903 | 0.4965414007 | 0.5458227073 | 0.2581474728 | 0.4999098023 | 0.7589233339 | 0.3274104787 | 0.6036916888 | 0.6333237252 | 0.4582233302 | 0.6497983215 | 0.8351387056 | 22000 | 67647 | 2188268 | 15,699,540 | 10.281776 | 30.09% | 416 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/resnet50_ssd__p09/record.json) |

### 8.3 YOLO26 Native

| 模型/权重 | AP50 | AP50:95 | AP75 | AP_small | AP_medium | AP_large | AR_max1 | AR_max10 | AR_max100 | AR_small | AR_medium | AR_large | images | ground_truth_boxes | detections | 参数量 | GMAC | MAC降幅 | 输入尺寸 | 验证batch | 精度标注 | 完整记录 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| [YOLO26 Native P00](../model_library/pruning_models_MIO-TCD/models/yolo26_native__p00__original.pt) | 0.9298822857 | 0.7250024120 | 0.8216441807 | 0.4793685414 | 0.7511276376 | 0.9140500501 | 0.4220474874 | 0.7733585414 | 0.7914099219 | 0.6408672750 | 0.8152680286 | 0.9451630819 | 22000 | 67647 | 288039 | 21,775,972 | 34.045133 | 0.00% | 640 | 32 | 原始权重副本；完整 val | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_native__p00/record.json) |
| [YOLO26 Native P01](../model_library/pruning_models_MIO-TCD/models/yolo26_native__p01__pruned.pt) | 0.9295500514 | 0.7247120377 | 0.8213827759 | 0.4789082461 | 0.7508601287 | 0.9133963938 | 0.4220760917 | 0.7731015514 | 0.7911389113 | 0.6401559263 | 0.8152873232 | 0.9449557655 | 22000 | 67647 | 284116 | 21,523,972 | 33.494630 | 1.62% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_native__p01/record.json) |
| [YOLO26 Native P02](../model_library/pruning_models_MIO-TCD/models/yolo26_native__p02__pruned.pt) | 0.9294521165 | 0.7240362779 | 0.8193136986 | 0.4779488092 | 0.7501807801 | 0.9129643015 | 0.4215120846 | 0.7724634725 | 0.7906924557 | 0.6397628698 | 0.8147892727 | 0.9445356738 | 22000 | 67647 | 292205 | 21,464,020 | 33.022771 | 3.00% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_native__p02/record.json) |
| [YOLO26 Native P03](../model_library/pruning_models_MIO-TCD/models/yolo26_native__p03__pruned.pt) | 0.9230585705 | 0.7186193875 | 0.8135483381 | 0.4679618490 | 0.7466075401 | 0.9129118411 | 0.4203908781 | 0.7687027793 | 0.7923886224 | 0.6477055793 | 0.8130946368 | 0.9444694808 | 22000 | 67647 | 901106 | 21,358,996 | 32.746138 | 3.82% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_native__p03/record.json) |
| [YOLO26 Native P04](../model_library/pruning_models_MIO-TCD/models/yolo26_native__p04__pruned.pt) | 0.9220293616 | 0.7162100244 | 0.8118465941 | 0.4669601725 | 0.7427695549 | 0.9107052347 | 0.4190180640 | 0.7664870969 | 0.7890251140 | 0.6450700260 | 0.8090180492 | 0.9414994854 | 22000 | 67647 | 894064 | 20,789,156 | 32.299904 | 5.13% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_native__p04/record.json) |
| [YOLO26 Native P05](../model_library/pruning_models_MIO-TCD/models/yolo26_native__p05__pruned.pt) | 0.9219289965 | 0.7152632245 | 0.8119171940 | 0.4672208961 | 0.7424217263 | 0.9072323726 | 0.4186183242 | 0.7659973903 | 0.7886048964 | 0.6454074193 | 0.8088812584 | 0.9396533079 | 22000 | 67647 | 902957 | 20,446,148 | 31.908973 | 6.27% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_native__p05/record.json) |
| [YOLO26 Native P06](../model_library/pruning_models_MIO-TCD/models/yolo26_native__p06__pruned.pt) | 0.9211952134 | 0.7143448938 | 0.8107212499 | 0.4658494526 | 0.7415721611 | 0.9072513125 | 0.4184374102 | 0.7653985462 | 0.7873725452 | 0.6427083598 | 0.8082604402 | 0.9396767446 | 22000 | 67647 | 874288 | 20,320,748 | 31.548346 | 7.33% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_native__p06/record.json) |
| [YOLO26 Native P07](../model_library/pruning_models_MIO-TCD/models/yolo26_native__p07__pruned.pt) | 0.9210541535 | 0.7128457187 | 0.8100352329 | 0.4647738248 | 0.7394172974 | 0.9056401702 | 0.4175963017 | 0.7637473549 | 0.7851241598 | 0.6405521902 | 0.8052816078 | 0.9384883500 | 22000 | 67647 | 872975 | 20,158,108 | 30.928912 | 9.15% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_native__p07/record.json) |
| [YOLO26 Native P08](../model_library/pruning_models_MIO-TCD/models/yolo26_native__p08__pruned.pt) | 0.9209608841 | 0.7098479433 | 0.8094600809 | 0.4634002397 | 0.7352149852 | 0.9016012672 | 0.4159264834 | 0.7612430035 | 0.7824068961 | 0.6403603976 | 0.8013819097 | 0.9341725512 | 22000 | 67647 | 869619 | 19,891,996 | 30.744413 | 9.70% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_native__p08/record.json) |
| [YOLO26 Native P09](../model_library/pruning_models_MIO-TCD/models/yolo26_native__p09__pruned.pt) | 0.9193853091 | 0.7091118789 | 0.8081552577 | 0.4621880163 | 0.7343015395 | 0.9016560466 | 0.4153626140 | 0.7611724396 | 0.7824555646 | 0.6402549322 | 0.8015650897 | 0.9342923728 | 22000 | 67647 | 859554 | 19,699,276 | 30.313309 | 10.96% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_native__p09/record.json) |

### 8.4 MobileNetV4 + YOLO26

| 模型/权重 | AP50 | AP50:95 | AP75 | AP_small | AP_medium | AP_large | AR_max1 | AR_max10 | AR_max100 | AR_small | AR_medium | AR_large | images | ground_truth_boxes | detections | 参数量 | GMAC | MAC降幅 | 输入尺寸 | 验证batch | 精度标注 | 完整记录 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| [MobileNetV4 + YOLO26 P00](../model_library/pruning_models_MIO-TCD/models/yolo26_mnv4__p00__original.pt) | 0.9246384181 | 0.7144746722 | 0.8084477026 | 0.4659260559 | 0.7398916102 | 0.9080912150 | 0.4181967242 | 0.7632484270 | 0.7822760865 | 0.6275552247 | 0.8068250496 | 0.9402682586 | 22000 | 67647 | 310037 | 20,805,748 | 21.847629 | 0.00% | 640 | 32 | 原始权重副本；完整 val | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_mnv4__p00/record.json) |
| [MobileNetV4 + YOLO26 P01](../model_library/pruning_models_MIO-TCD/models/yolo26_mnv4__p01__pruned.pt) | 0.9246408869 | 0.7145176603 | 0.8084120501 | 0.4658469118 | 0.7400256207 | 0.9080886484 | 0.4182444755 | 0.7632512185 | 0.7823219125 | 0.6275510276 | 0.8069485503 | 0.9402506467 | 22000 | 67647 | 310380 | 20,719,476 | 21.711232 | 0.62% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_mnv4__p01/record.json) |
| [MobileNetV4 + YOLO26 P02](../model_library/pruning_models_MIO-TCD/models/yolo26_mnv4__p02__pruned.pt) | 0.9244425820 | 0.7142285542 | 0.8078825027 | 0.4655494800 | 0.7395245823 | 0.9082628715 | 0.4181915822 | 0.7629703490 | 0.7821356873 | 0.6275786206 | 0.8063481126 | 0.9403845119 | 22000 | 67647 | 312911 | 20,247,196 | 21.438400 | 1.87% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_mnv4__p02/record.json) |
| [MobileNetV4 + YOLO26 P03](../model_library/pruning_models_MIO-TCD/models/yolo26_mnv4__p03__pruned.pt) | 0.9245798549 | 0.7142964286 | 0.8081685197 | 0.4654777183 | 0.7393818797 | 0.9083736323 | 0.4184550844 | 0.7631587476 | 0.7822311583 | 0.6274526350 | 0.8064293862 | 0.9407238941 | 22000 | 67647 | 310837 | 19,627,412 | 21.168518 | 3.11% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_mnv4__p03/record.json) |
| [MobileNetV4 + YOLO26 P04](../model_library/pruning_models_MIO-TCD/models/yolo26_mnv4__p04__pruned.pt) | 0.9247602571 | 0.7143612446 | 0.8081969579 | 0.4654933490 | 0.7396813894 | 0.9082659225 | 0.4182991407 | 0.7630338297 | 0.7820115882 | 0.6271047674 | 0.8062625154 | 0.9405418137 | 22000 | 67647 | 308684 | 19,186,500 | 20.900698 | 4.33% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_mnv4__p04/record.json) |
| [MobileNetV4 + YOLO26 P05](../model_library/pruning_models_MIO-TCD/models/yolo26_mnv4__p05__pruned.pt) | 0.9248519311 | 0.7141338864 | 0.8080691378 | 0.4653532126 | 0.7390519065 | 0.9076595459 | 0.4181404291 | 0.7625685498 | 0.7816066864 | 0.6267237022 | 0.8056881771 | 0.9401526913 | 22000 | 67647 | 308588 | 18,736,404 | 20.644416 | 5.51% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_mnv4__p05/record.json) |
| [MobileNetV4 + YOLO26 P06](../model_library/pruning_models_MIO-TCD/models/yolo26_mnv4__p06__pruned.pt) | 0.9239267562 | 0.7094969965 | 0.8028857228 | 0.4626709599 | 0.7313478581 | 0.9070647120 | 0.4165764957 | 0.7587757092 | 0.7773874033 | 0.6239106602 | 0.7979573833 | 0.9399618278 | 22000 | 67647 | 304411 | 18,429,036 | 20.068518 | 8.14% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_mnv4__p06/record.json) |
| [MobileNetV4 + YOLO26 P07](../model_library/pruning_models_MIO-TCD/models/yolo26_mnv4__p07__pruned.pt) | 0.9239203428 | 0.7062904004 | 0.8004201660 | 0.4594746071 | 0.7254618998 | 0.9071126563 | 0.4155955430 | 0.7554895130 | 0.7738305077 | 0.6203545770 | 0.7923036323 | 0.9398456660 | 22000 | 67647 | 305123 | 18,336,660 | 19.882829 | 8.99% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_mnv4__p07/record.json) |
| [MobileNetV4 + YOLO26 P08](../model_library/pruning_models_MIO-TCD/models/yolo26_mnv4__p08__pruned.pt) | 0.9239887653 | 0.7058927500 | 0.8001975595 | 0.4594902239 | 0.7247190286 | 0.9065802590 | 0.4154579589 | 0.7549605242 | 0.7729302221 | 0.6191251654 | 0.7913189688 | 0.9395360941 | 22000 | 67647 | 305572 | 17,947,444 | 19.659267 | 10.02% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_mnv4__p08/record.json) |
| [MobileNetV4 + YOLO26 P09](../model_library/pruning_models_MIO-TCD/models/yolo26_mnv4__p09__pruned.pt) | 0.9242494131 | 0.7061055166 | 0.8003269686 | 0.4591856722 | 0.7253525059 | 0.9065064439 | 0.4152740447 | 0.7550387578 | 0.7731201445 | 0.6195347288 | 0.7915628133 | 0.9394199780 | 22000 | 67647 | 311504 | 17,818,388 | 19.435805 | 11.04% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_mnv4__p09/record.json) |

### 8.5 EfficientNetV2-S + YOLO26

| 模型/权重 | AP50 | AP50:95 | AP75 | AP_small | AP_medium | AP_large | AR_max1 | AR_max10 | AR_max100 | AR_small | AR_medium | AR_large | images | ground_truth_boxes | detections | 参数量 | GMAC | MAC降幅 | 输入尺寸 | 验证batch | 精度标注 | 完整记录 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| [EfficientNetV2-S + YOLO26 P00](../model_library/pruning_models_MIO-TCD/models/yolo26_effv2s__p00__original.pt) | 0.9271231693 | 0.7181475303 | 0.8125668074 | 0.4696774825 | 0.7451220568 | 0.9091791625 | 0.4207633917 | 0.7657281394 | 0.7833522428 | 0.6279351150 | 0.8076647224 | 0.9425196300 | 22000 | 67647 | 303407 | 33,939,828 | 38.378858 | 0.00% | 640 | 32 | 原始权重副本；完整 val | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_effv2s__p00/record.json) |
| [EfficientNetV2-S + YOLO26 P01](../model_library/pruning_models_MIO-TCD/models/yolo26_effv2s__p01__pruned.pt) | 0.9084622765 | 0.6929387574 | 0.7833597114 | 0.4483369129 | 0.7202202373 | 0.8902938910 | 0.4092458805 | 0.7495513987 | 0.7691438569 | 0.6161703168 | 0.7923092667 | 0.9281372595 | 22000 | 67647 | 357635 | 33,720,116 | 36.888908 | 3.88% | 640 | 32 | 等 MAC 档位；无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_effv2s__p01/record.json) |
| [EfficientNetV2-S + YOLO26 P02](../model_library/pruning_models_MIO-TCD/models/yolo26_effv2s__p02__pruned.pt) | 0.9084622765 | 0.6929387574 | 0.7833597114 | 0.4483369129 | 0.7202202373 | 0.8902938910 | 0.4092458805 | 0.7495513987 | 0.7691438569 | 0.6161703168 | 0.7923092667 | 0.9281372595 | 22000 | 67647 | 357635 | 33,720,116 | 36.888908 | 3.88% | 640 | 32 | 等 MAC 档位；无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_effv2s__p02/record.json) |
| [EfficientNetV2-S + YOLO26 P03](../model_library/pruning_models_MIO-TCD/models/yolo26_effv2s__p03__pruned.pt) | 0.9084768788 | 0.6928117903 | 0.7833811818 | 0.4483365239 | 0.7202099388 | 0.8902780686 | 0.4092697680 | 0.7495567730 | 0.7691369745 | 0.6161505061 | 0.7923569032 | 0.9280696788 | 22000 | 67647 | 357606 | 33,580,964 | 36.806669 | 4.10% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_effv2s__p03/record.json) |
| [EfficientNetV2-S + YOLO26 P04](../model_library/pruning_models_MIO-TCD/models/yolo26_effv2s__p04__pruned.pt) | 0.5954366312 | 0.4132110295 | 0.4570797129 | 0.2308523361 | 0.4386952875 | 0.6604536941 | 0.2903667772 | 0.5845343700 | 0.6277710393 | 0.4966074438 | 0.6431671974 | 0.7789024790 | 22000 | 67647 | 904652 | 32,903,956 | 35.208780 | 8.26% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_effv2s__p04/record.json) |
| [EfficientNetV2-S + YOLO26 P05](../model_library/pruning_models_MIO-TCD/models/yolo26_effv2s__p05__pruned.pt) | 0.5969083057 | 0.4144440991 | 0.4584233490 | 0.2311817476 | 0.4395416062 | 0.6626878878 | 0.2913220234 | 0.5852740975 | 0.6282729554 | 0.4965839990 | 0.6437287936 | 0.7801358563 | 22000 | 67647 | 897709 | 32,014,596 | 34.795778 | 9.34% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_effv2s__p05/record.json) |
| [EfficientNetV2-S + YOLO26 P06](../model_library/pruning_models_MIO-TCD/models/yolo26_effv2s__p06__pruned.pt) | 0.5982300312 | 0.4152797653 | 0.4594423833 | 0.2329645386 | 0.4372807193 | 0.6620058119 | 0.2909955996 | 0.5839207767 | 0.6313415857 | 0.5028978774 | 0.6465476742 | 0.7796941271 | 22000 | 67647 | 1036640 | 31,731,684 | 34.462424 | 10.20% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_effv2s__p06/record.json) |
| [EfficientNetV2-S + YOLO26 P07](../model_library/pruning_models_MIO-TCD/models/yolo26_effv2s__p07__pruned.pt) | 0.5997664771 | 0.4167051786 | 0.4611494728 | 0.2329970299 | 0.4389772119 | 0.6636634834 | 0.2923455223 | 0.5845523312 | 0.6320138083 | 0.5031465939 | 0.6474837966 | 0.7811521737 | 22000 | 67647 | 1040031 | 31,149,044 | 34.130879 | 11.07% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_effv2s__p07/record.json) |
| [EfficientNetV2-S + YOLO26 P08](../model_library/pruning_models_MIO-TCD/models/yolo26_effv2s__p08__pruned.pt) | 0.4593559500 | 0.3059838995 | 0.3324954212 | 0.1425747736 | 0.3332276937 | 0.5309985513 | 0.2509929254 | 0.5034026219 | 0.5571485196 | 0.4149657989 | 0.5700161233 | 0.7195769057 | 22000 | 67647 | 1138420 | 31,027,140 | 32.776024 | 14.60% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_effv2s__p08/record.json) |
| [EfficientNetV2-S + YOLO26 P09](../model_library/pruning_models_MIO-TCD/models/yolo26_effv2s__p09__pruned.pt) | 0.4590842972 | 0.3059509370 | 0.3325749436 | 0.1423237396 | 0.3332101617 | 0.5309217375 | 0.2511877497 | 0.5033341841 | 0.5576313044 | 0.4150419823 | 0.5707008773 | 0.7201674282 | 22000 | 67647 | 1151551 | 30,891,012 | 32.595927 | 15.07% | 640 | 32 | 无微调物理剪枝；完整 val 通过 | [JSON](../model_library/pruning_models_MIO-TCD/validation/yolo26_effv2s__p09/record.json) |

上述数值全部来自各档归档目录内的 `metrics.json`；`ground_truth.coco.json`、`detections.coco.json`、`performance.json` 和统一 `record.json` 同目录保留。AP/AR 使用 0–1 原值，MAC 不包含解码与 NMS，不能直接等同于设备延迟。

## 9. 文件保留规则

- 原始训练实验本地仅保留 `best.pt`，不重复下载 `last.pt` 和逐 epoch 权重。
- 剪枝归档保留 5 组 P00–P09 共 50 份权重，并逐档保留完整正式 COCO validation。
- 正式 validation 保留 `metrics.json`、`performance.json`、`ground_truth.coco.json`、`detections.coco.json` 和统一 `record.json`。
- 训练配置、剪枝历史、provenance 和 SHA-256 清单随模型归档。
- UA-DETRAC 的 50 档原始/剪枝模型及结果继续保留在 [实验数据-DETRAC.md](实验数据-DETRAC.md)，本次没有删除或改写 UA-DETRAC 数据。
