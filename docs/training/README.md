# 五模型训练与交付

先看[模型库](../../model_library/README.md)选模型；想查全部参数和原始指标，看[实验记录](experiment_records.md)；要实际运行，看[安装与复现](reproduce.md)。历史失败尝试不混入正式结果。

PPO调度器的3块Orin Nano simulation、30个联合动作和恢复微调流程见
[scheduler_simulation.md](scheduler_simulation.md)。
ResNet-50 SSD 十模型 PPO 的完整调参与当前通过门禁的仿真权重见
[resnet50_scheduler_tuning.md](resnet50_scheduler_tuning.md)。
本机Apple MPS的20k-step链路验证见
[PPO MPS预训练smoke](../experiments/ppo_mps_pretrain_smoke_2026-09-01.md)。

## 已完成的实验

| 模型 | 实际训练 | 硬件与batch | 选定原权重 | 统一val AP50-95 |
|---|---|---|---:|---:|
| V1 VGG-19 + classic SSD | 16轮 | 单卡PRO6000，256×累积4；与V2各占一卡 | 第16轮 | 53.55% |
| V2 ResNet-50 + classic SSD | 16轮 | 单卡PRO6000，256×累积4；非DDP | 第16轮 | 54.18% |
| V3 YOLO26m Native | 26轮后手动停止 | 双卡DDP，global128 | 第14轮 | 67.07% |
| V4 MobileNetV4 + YOLO26 | 33轮early stopping | 双卡DDP，global320 | 第13轮 | 63.39% |
| V5 EfficientNetV2-S + YOLO26 | 13轮后手动停止 | 双卡DDP，global64、累积约2；关闭AMP | 第6轮 | 67.58% |

V1/V2最终交付是第16轮last：分别比第8轮/第3轮loss-best的COCO主指标更好。训练器的 `best.pt` 按validation loss选，不能把它直接称为COCO AP最高。V3–V5使用训练validation fitness选出的best。

## 指标怎么读

正式结果统一来自完整val：16,473图、121,644个车辆GT。COCO AP50-95是主指标，AP50/AP75分别看较宽松/较严格定位，小中大AP按COCO面积分组，AR100为每图最多100框下的平均召回。

训练日志中的loss、Ultralytics内部P/R/mAP用于观察训练，不冒充统一COCO结果。SSD没有逐轮AP/P/R；train loss下降而val loss上升只能提示疑似过拟合，不能替代实际检测AP。V1/V2第16轮的AP提升就说明了这一区别。

所有统一评测：score .001、ignored-region IoA .5、COCO IoU .50:.95、maxDets100；SSD实际执行NMS .5，YOLO26 end-to-end跳过传统NMS。SSD输入416、YOLO输入640且结构/初始化不同，这是异构模型比较，不是严格的单一backbone消融。test从未用于本次选择或填表。

## 数据与文件边界

- `model_library/logs/v*/training/`与`model_library/runtime/records/v*/training/`：原始逐轮日志和实际服务器配置；旧training路径保留链接，不改历史值。
- `model_library/runtime/configs/v*/train.yaml`：方便重跑的配置；仅输出路径换到新目录，不续跑smoke或覆盖原实验。
- `model_library/v*/validation/metrics.json`：正式指标唯一机器可读来源。
- `weights/original.pt`：对应这组指标的原始训练checkpoint，未剪枝/量化；SHA在manifest与说明中。
- `model_library/runtime/configs/legacy/`：历史smoke/失败配置。旧SimpleGrid/VGG与一次性队列脚本已清理。

2026-08-31 10:59核验：五份训练原权重、五组正式指标、原始日志和完整COCO JSON均已下载到模型库。35份staging文件大小/SHA通过，五组指标与本表一致，各组完整val均为16,473图/121,644 GT，预测数量与各自metrics一致。详情在`model_library/logs/root_vision_runs/final_delivery_20260830/verification.json`。本次目录整理已补齐当前50档的CPU单图加载/推理检查，全部通过；没有重新运行完整COCO评测。可用 `python model_library/sourcecode/tools/sync_model_library.py --check-only` 复核文件层状态。
