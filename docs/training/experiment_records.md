# 视觉模型实验记录表

## 1. 实验模型

2026-08-30 架构更新：新 V1/V2 使用 **经典 SSD MultiBox（三尺度、每位置 4 个默认框）**，
无 FPN/PAN、attention 或 YOLO 检测头。新模型 ID 为 `vgg19_ssd` / `resnet50_ssd`，
revision 为 `classic_ssd3_v1`，配置与入口见 [SSD Spec](../spec/classic-ssd-head-spec.md)。
训练时实现位于 dev 工作区；2026-08-30已整理进master的model_library，旧simp实验分支保留。下表分支/源码基线指原训练来源，不代表需要切分支才能使用当前模型库。
下方历史 SimpleGrid 行和第 4 节旧前向数据保持原身份，不能当作新 SSD 结果。

| ID | 模型 ID | 简称 | Backbone | Neck | Detection head | 输入 | 分支 |
|---|---|---|---|---|---|---:|---|
| V1（新） | `vgg19_ssd` | `VGG-19 + SSD` | TorchVision VGG-19 pool3/pool4/pool5 | 无 | 经典 SSD MultiBox：三尺度各自 3×3 分类卷积 + 3×3 回归卷积，每位置 4 默认框 | 416 × 416 | dev 新实现；旧 simp 分支未改写 |
| V2（新） | `resnet50_ssd` | `ResNet-50 + SSD` | TorchVision ResNet-50 layer2/layer3/layer4 | 无 | 经典 SSD MultiBox：三尺度各自 3×3 分类卷积 + 3×3 回归卷积，每位置 4 默认框 | 416 × 416 | dev 新实现；旧 simp 分支未改写 |
| V1（历史） | `vgg19_simplegrid` | `VGG-19 + SimpleGrid` | TorchVision VGG-19 convolutional features | 无 | SimpleGridHead：3 × 3 Conv + BN + ReLU + 1 × 1 Conv | 416 × 416 | `codex/dev_vgg19_simp` |
| V2（历史） | `resnet50_simplegrid` | `ResNet-50 + SimpleGrid` | TorchVision ResNet-50 stem 至 layer4 | 无 | SimpleGridHead：3 × 3 Conv + BN + ReLU + 1 × 1 Conv | 416 × 416 | `codex/dev_resnet50_simp` |
| V3 | `yolo26_native` | `YOLO26m + Native` | 官方 YOLO26m C3k2 backbone | 官方 residual SPPF + C2PSA + FPN/PAN | 官方 YOLO26 end-to-end Detect，`reg_max=1` | 640 × 640 | `codex/dev_yolo26_native` |
| V4 | `yolo26_mnv4` | `MobileNetV4 + YOLO26` | timm MobileNetV4-Conv-Medium | 1 × 1 adapters + YOLO26m-scale SPPF + C2PSA + FPN/PAN | YOLO26 end-to-end Detect，`reg_max=1` | 640 × 640 | `codex/dev_yolo26_mnv4` |
| V5 | `yolo26_effv2s` | `EfficientNetV2-S + YOLO26` | TorchVision EfficientNetV2-S | 1 × 1 adapters + YOLO26m-scale SPPF + C2PSA + FPN/PAN | YOLO26 end-to-end Detect，`reg_max=1` | 640 × 640 | `codex/dev_yolo26_effv2s` |

## 2. 特征接口

| ID | P3/8 | P4/16 | P5/32 | Detector 输出 |
|---|---|---|---|---|
| V1（新 SSD） | 256 channels / 52² | 512 channels / 26² | 512 channels / 13² | 分类 `[B,14196,2]` + 回归 `[B,14196,4]`；推理原图 boxes/scores/labels |
| V1（历史 SimpleGrid） | 无 | 无 | 512 channels | `[B, 13, 13, 5]` |
| V2（新 SSD） | 512 channels / 52² | 1024 channels / 26² | 2048 channels / 13² | 分类 `[B,14196,2]` + 回归 `[B,14196,4]`；推理原图 boxes/scores/labels |
| V2（历史 SimpleGrid） | 无 | 无 | 2048 channels | `[B, 13, 13, 5]` |
| V3 | 官方 YOLO26m | 官方 YOLO26m | 官方 YOLO26m | P3/P4/P5 end-to-end Detect |
| V4 | 80 → 256 | 160 → 512 | 960 → 512 | P3/P4/P5 end-to-end Detect |
| V5 | 64 → 256 | 160 → 512 | 1280 → 512 | P3/P4/P5 end-to-end Detect |

## 3. 初始化记录

| ID | Backbone 初始化 | Neck 初始化 | Head 初始化 | 固定源码版本 |
|---|---|---|---|---|
| V1（新 SSD 配置） | 本地 `vgg19-imagenet.safetensors`，ImageNet-1K | 不适用 | SSD 分类/回归卷积 Xavier 随机 | torch 2.6.0 / torchvision 0.21.0，独立 SSD 环境 |
| V2（新 SSD 配置） | 本地 `resnet50-11ad3fa6.pth`，ImageNet-1K | 不适用 | SSD 分类/回归卷积 Xavier 随机 | torch 2.6.0 / torchvision 0.21.0，独立 SSD 环境 |
| V1（历史 SimpleGrid） | ImageNet-1K | 不适用 | 随机 | TorchVision `3ac97aa9120137381ed1060f37237e44485ac2aa` |
| V2（历史 SimpleGrid） | ImageNet-1K | 不适用 | 随机 | TorchVision `3ac97aa9120137381ed1060f37237e44485ac2aa` |
| V3 | `yolo26m.pt` | `yolo26m.pt` | 类别无关部分由 `yolo26m.pt` 迁移，`nc=80 → 1` 的类别相关层重新初始化；实际迁移 756/768 items | Ultralytics `4b39631bbd59ebc9fb71d2fc524549809b278a1e` |
| V4 | ImageNet-1K | 随机 | 随机 | timm `9a5261e31b3b5128526eb2658333b4c0a54464ae`；Ultralytics `4b39631bbd59ebc9fb71d2fc524549809b278a1e` |
| V5 | ImageNet-1K | 随机 | 随机 | TorchVision `3ac97aa9120137381ed1060f37237e44485ac2aa`；Ultralytics `4b39631bbd59ebc9fb71d2fc524549809b278a1e` |

## 4. 本机前向传播记录

本节 2026-08-28 的 V1/V2 均为历史 SimpleGridHead，不是 SSD；只记录本机结构级前向烟雾测试，其“初始化模式”不代表远端正式训练的权重初始化。正式运行以第 5 节为准。

| 日期 | ID | Git commit | 输入图片 | 输入 tensor | 设备 | 初始化模式 | 参数量 | 输出 | 单次冷启动耗时 | 状态 |
|---|---|---|---|---|---|---|---:|---|---:|---|
| 2026-08-28 | V1 | `3a4415f` | `detrac_10_MVI_20062/image000001.jpg` | `[1,3,416,416]` | MPS | 无权重下载 / 随机 | 21,205,829 | `[1,13,13,5]` | 375.372 ms | 通过 |
| 2026-08-28 | V2 | `b391673` | `detrac_10_MVI_20062/image000001.jpg` | `[1,3,416,416]` | MPS | 无权重下载 / 随机 | 28,228,421 | `[1,13,13,5]` | 1159.572 ms | 通过 |
| 2026-08-28 | V3 | `9eb8891` | `detrac_10_MVI_20062/image000001.jpg` | `[1,3,640,640]` | MPS | `yolo26m.yaml` / 随机 | 21,896,248 | `[1,300,6]`；P3/P4/P5=`80²/40²/20²` | 2057.478 ms | 通过 |
| 2026-08-28 | V4 | `d24b1af` | `detrac_10_MVI_20062/image000001.jpg` | `[1,3,640,640]` | MPS | backbone 随机；`nc=1` | 20,804,206 | `[1,300,6]`；P3/P4/P5=`80²/40²/20²` | 404.973 ms | 通过 |
| 2026-08-28 | V5 | `0bc6963` | `detrac_10_MVI_20062/image000001.jpg` | `[1,3,640,640]` | MPS | backbone 随机；`nc=1` | 33,938,286 | `[1,300,6]`；P3/P4/P5=`80²/40²/20²` | 801.625 ms | 通过 |

## 5. 正式训练记录

旧 SimpleGrid 配置与新 SSD 运行分开保留。V1/V2 新 SSD 的实际训练与选定评测结果记录于第 5–7 节，并在第 9 节同步模型状态；2026-08-30按用户五组最终交付要求归档。

固定数据划分：seed `20260828`；train 48 sequences、67,318 images、476,637 vehicle boxes；validation 12 sequences、16,473 images、121,644 vehicle boxes。

`epochs`、batch 和硬件均记录实际运行值；未运行实验不预填“单卡 L20”或其他假定。DDP 下 global batch 是所有 rank 的总和。

| run_id | ID | 源码基线 | 实际硬件 | 并行方式 | 输入 | 初始化 | optimizer | epochs 上限 / 实际 | batch（global / per-GPU / accumulation） | effective batch | 初始 LR | weight decay | warmup | scheduler | AMP/TF32 | early stopping | seed | 状态 |
|---|---|---|---|---|---:|---|---|---|---|---:|---:|---:|---|---|---|---|---:|---|
| 待填写 | V1（历史 SimpleGrid） | `codex/dev_vgg19_simp` | — | — | 416 | ImageNet backbone | AdamW | 100 / — | — | — | 0.0003 | 0.0001 | 3 epochs | cosine | FP16/是 | val loss，patience 20，min delta 0.0001 | 42 | 未运行 |
| `v1-vgg19-ssd-pro6000-b256-ampfix-20260830-e16` | V1 | `dev@a6b24a0` + 未提交 SSD/AMP 修复快照，源码 SHA-256 见 provenance | 1 × NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB | 单卡 GPU0；与 V2 各占一卡并行，非 DDP | 416 | 离线 ImageNet VGG-19；SSD head 随机；不续跑 smoke | AdamW | 16 / 16 | 256 / 256 / 4 | 1024（名义） | 0.0003 | 0.0001 | 3 epochs | cosine，最低 LR 比例 0.03 | FP16/是，init scale 1024 | val loss，patience 20，min delta 0.0001；未触发 | 42 | 完成，退出码0；1056次有效更新、0溢出；loss best=第8轮；按第8/16轮COCO AP50-95对比选第16轮 |
| 待填写 | V2（历史 SimpleGrid） | `codex/dev_resnet50_simp` | — | — | 416 | ImageNet backbone | AdamW | 100 / — | — | — | 0.0003 | 0.0001 | 3 epochs | cosine | FP16/是 | val loss，patience 20，min delta 0.0001 | 42 | 未运行 |
| `v2-resnet50-ssd-pro6000-b256-ampfix-20260830-e16` | V2 | `dev@a6b24a0` + 未提交 SSD/AMP 修复快照，源码 SHA-256 见 provenance | 1 × NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB | 单卡 GPU1；与 V1 各占一卡并行，非 DDP | 416 | 离线 ImageNet ResNet-50；SSD head 随机；不续跑 smoke | AdamW | 16 / 16 | 256 / 256 / 4 | 1024（名义） | 0.0003 | 0.0001 | 3 epochs | cosine，最低 LR 比例 0.03 | FP16/是，init scale 1024 | val loss，patience 20，min delta 0.0001；未触发 | 42 | 完成，退出码0；1056次有效更新、0溢出；loss best=第3轮；本次按第3/16轮COCO AP50-95对比选第16轮 |
| `v3-yolo26-native-pro6000x2-20260828-e26` | V3 | `codex/dev_yolo26_native@fef2bba3` | 2 × NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB | PyTorch DDP，GPU 0/1 | 640 | `yolo26m.pt`，756/768 items 迁移 | AdamW | 100 / 26 | 128 / 64 / 1 | 128 | 0.001 | 0.0005 | 3 epochs | cosine | FP16/是 | validation fitness，patience 20 | 42 | 用户在第 26 轮完整落盘后手动停止；`best.pt`=第 14 轮；可由 `last.pt` 恢复；canonical val 已完成 |
| `v4-yolo26-mnv4-pro6000x2-b320-20260828-e33` | V4 | `codex/dev_yolo26_mnv4@cb7155c0` | 2 × NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB | PyTorch DDP，GPU 0/1 | 640 | MobileNetV4 ImageNet-1K backbone，neck/head 随机 | AdamW | 35 / 33 | 320 / 160 / 1 | 320 | 0.001 | 0.0005 | 3 epochs | cosine | FP16/是 | validation fitness，patience 20 | 42 | 连续 20 轮未刷新最佳后 early stopping；`best.pt`=第 13 轮；canonical val 已完成 |
| `v5-yolo26-effv2s-pro6000x2-b64-noamp-20260830-e13` | V5 | `codex/dev_yolo26_effv2s@834d9820` 快照 | 2 × NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB | PyTorch DDP，GPU 0/1 | 640 | 离线 EfficientNetV2-S ImageNet-1K backbone，neck/head 随机；不续跑 smoke | AdamW | 16 / 13 | 64 / 32 / warmup 1→2，之后 2 | 128（warmup 动态） | 0.001 | 0.0005 | 3 epochs | cosine | 关闭/是 | validation fitness，patience 20；本次未触发 | 42 | 用户主动停止；`best.pt`=第 6 轮，`last.pt`=第 13 轮，epoch0–12 均保留；canonical val 成功，退出码 0 |

V5 本次配置：`vision_experiments/yolo26_effv2s_pro6000_2gpu_e16_b64_noamp.yaml`，`nbs=128`，梯度累积由训练器调度；最后 10 轮关闭 mosaic（本次从第 7 轮起）。实际运行 torch 2.8.0+cu128 / Ultralytics 8.4.130，服务器依赖含已有补丁，不能当作第 3 节纯净上游版本。训练于 2026-08-30 18:32（北京时间）按用户要求终止，训练退出码 1 为人为停止结果，不是正常跑满 16 轮；评测于 18:33:45–18:38:09 完成，耗时 264 秒。完整溯源见 `runs/vision_pro6000_20260830_noamp/yolo26_effv2s/run_metadata.md`。
V2 SSD 本次实际环境为 torch `2.8.0+cu128` / torchvision `0.23.0+cu128`，不是第3节所列初始本地测试依赖。实际配置、逐轮日志及源码/预训练权重哈希已同步到 `runs/vision_ssd_pro6000_b256_ampfix_20260830/resnet50_ssd/{config.yaml,metrics.jsonl,provenance.json}`。训练正常完成16轮，逐轮checkpoint留在服务器；最终checkpoint选用依据与训练器的loss best分开记录。
## 6. 统一 validation 评估记录

本节只记录 canonical validation，不把 Ultralytics 训练期内部 mAP 抄入统一评测表，也不使用 test 集。固定标准如下：

- 数据：`UA-DETRAC/derived/manifests/val.jsonl`，12 个完整 sequence，16,473 张图，121,644 个 vehicle GT；原图坐标，单类别 `vehicle`。
- checkpoint：V2 SSD比较第3轮loss best与第16轮last后，按COCO AP50-95选第16轮，SHA-256 `81f4249e596d0a68dc12108bd507e8b02e144b20e0fb72827ad7852d85fb3d03`；仅代表这两个已评测候选中更优，非全部16轮最优。V3–V5使用训练期validation fitness选出的best.pt：V3第14轮SHA-256 `6512955bc4c0b26257c23313d67b504f2ce1066cb4d050f71d33b21f560b5048`，V4第13轮SHA-256 `3ed8862fc0064d860cd072c4c410a71d277ebe8061a3c51317b6a6fc0df5b8b6`，V5第6轮（内部epoch=5）SHA-256 `39285d77d53721fb4058c6496285dd5e6a9e39819d16971db5c669151c392b5c`。
- 推理：V2 SSD为416×416、FP32，实际执行NMS0.5，NMS前每类topk1000；V3–V5为640×640。共同score threshold为0.001、每图最多100个detection。YOLO26 end-to-end路径跳过传统NMS，不能把传入阈值表述为该路径实际执行了NMS。
- ignored region：若 detection 自身面积被 ignored region 覆盖的 IoA `>= 0.5`，则在 COCOeval 前过滤。
- 评分：`vision_eval/coco_detection.py` + `pycocotools.COCOeval`，bbox IoU `0.50:0.95`，`maxDets=[1,10,100]`；AP/AR 均按 COCO 定义计算。

| run_id | ID | split | checkpoint | evaluator commit | images | GT boxes | detections | AP50-95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AR100 | 结果目录 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 待填写 | V1（历史 SimpleGrid） | val | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `v1-vgg19-ssd-pro6000-b256-ampfix-20260830-e16` | V1 | val | `last.pt` (epoch 16；两候选中AP50-95更优) | `ba9582b`（共享COCO；SSD入口SHA见下） | 16,473 | 121,644 | 1,334,422 | 0.535540 | 0.831173 | 0.616492 | 0.309772 | 0.504499 | 0.687195 | 0.617049 | `runs/vision_ssd_pro6000_b256_ampfix_20260830/vgg19_ssd/validation_coco_last_epoch016_gpu1_20260830/` |
| 待填写 | V2（历史 SimpleGrid） | val | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `v2-resnet50-ssd-pro6000-b256-ampfix-20260830-e16` | V2 | val | `last.pt` (epoch 16；两候选中AP50-95更优) | `ba9582b`（共享COCO；SSD入口SHA见下） | 16,473 | 121,644 | 665,445 | 0.541784 | 0.796141 | 0.634862 | 0.310915 | 0.542873 | 0.689436 | 0.650367 | `runs/vision_ssd_pro6000_b256_ampfix_20260830/resnet50_ssd/validation_coco_last_epoch016_20260830/` |
| `v3-yolo26-native-pro6000x2-20260828-e26` | V3 | val | `best.pt` (epoch 14) | `ba9582b` | 16,473 | 121,644 | 206,460 | 0.670740 | 0.877135 | 0.793216 | 0.406064 | 0.637871 | 0.794451 | 0.713713 | `runs/vision_pro6000_2gpu/yolo26_native/validation_coco/` |
| `v4-yolo26-mnv4-pro6000x2-b320-20260828-e33` | V4 | val | `best.pt` (epoch 13) | `ba9582b` | 16,473 | 121,644 | 162,618 | 0.633870 | 0.860892 | 0.756597 | 0.388050 | 0.596294 | 0.768183 | 0.682030 | `runs/vision_pro6000_2gpu/yolo26_mnv4/validation_coco/` |
| `v5-yolo26-effv2s-pro6000x2-b64-noamp-20260830-e13` | V5 | val | `best.pt` (epoch 6) | `ba9582b` | 16,473 | 121,644 | 190,056 | 0.675781 | 0.883971 | 0.802675 | 0.401121 | 0.655165 | 0.778168 | 0.722859 | `runs/vision_pro6000_20260830_noamp/yolo26_effv2s/validation_coco/` |

V5 三份原始评测 JSON 已同步至本机上述目录，SHA-256 与服务器一致。`metrics.json` SHA-256：`1d3b52dcb01e65be8b012b114d7560a75aef4835614efbc0f669ad06dcdc78ff`；评测入口与共享 evaluator 源文件的本地/远端哈希一致，详见本次 `run_metadata.md`。
V2 SSD正式评测于2026-08-30 20:59:35开始，耗时187.4407秒，退出0。第3轮AP50-95为0.512519616，第16轮为0.541784046，提升2.926443个百分点；AP50从0.821395616降至0.796141160，不能表述为所有指标都改善。两次评测的完整对比、checkpoint与JSON哈希见 `runs/v2_coco_compare_20260830/state.json`；SSD入口SHA-256为 `e9c2271747460245061f73622cceb73f1c876ae3b876ff6d6f9a61498e603d5a`，metrics SHA-256为 `9f3ce1723555cc7a0e188c155cbd111c832f77f4d7d25a70adc556ea63d813cb`。本地选定权重归档及说明位于 `trained_weights/V2_resnet50_ssd_PRO6000_20260830/`，下载完成状态以文件SHA-256校验为准。
V1 SSD最终选用第16轮last，SHA-256 `08a369407e1ae89f8c0df50e0b0facb90abd2606ec46793ab4670d2ac8eace54`；第8轮loss-best canonical AP50-95为0.527305381，第16轮为0.535539552（+0.823417个百分点），只代表两候选中主指标更优。第16轮于2026-08-30 21:13:12–21:16:47在物理GPU1完成统一val，耗时214.7973秒、退出0；训练仍为单卡GPU0。评测标准与上方V2 SSD相同，实际环境也为torch2.8.0+cu128/torchvision0.23.0+cu128。评测state及JSON哈希见 `runs/v1_last_gpu1_20260830/state.json`。旧GPU0第16轮评测为人工中止，未将其半成品作为结果。

五组最终对应权重/结果与文件层校验状态见 `trained_weights/交付清单.md` 和 `runs/final_delivery_20260830/manifest.json`。本表的正式数值已核对原始metrics；归档下载及加载校验仍需单独通过。

## 7. 训练曲线诊断记录

| run_id | ID | 训练日志 | 实际 epochs | best epoch | 曲线信号 | 末段趋势证据 |
|---|---|---|---:|---:|---|---|
| 待填写 | V1（历史 SimpleGrid） |  |  |  |  |  |
| `v1-vgg19-ssd-pro6000-b256-ampfix-20260830-e16` | V1 | `runs/vision_ssd_pro6000_b256_ampfix_20260830/vgg19_ssd/metrics.jsonl` | 16 | 8（loss）；16（两候选COCO主指标选定） | 末段轻微loss分化，不能据此认定整体AP退化 | 末5轮train -2.63%、val +1.50%；第8→16轮val 2.338886→2.442717，canonical AP50-95 0.527305→0.535540（+0.82个百分点）；AP50下降，其他六项主指标提升 |
| 待填写 | V2（历史 SimpleGrid） |  |  |  |  |  |
| `v2-resnet50-ssd-pro6000-b256-ampfix-20260830-e16` | V2 | `runs/vision_ssd_pro6000_b256_ampfix_20260830/resnet50_ssd/metrics.jsonl` | 16 | 3（loss）；16（已测两候选COCO主指标选定） | loss出现疑似分类过拟合信号，但不能据此认定整体AP退化 | 脚本末5轮：train -3.49%、val +3.18%；第3→16轮val 2.560316→3.498424，同时canonical AP50-95 0.512520→0.541784（+2.93个百分点），AP50下降、AP75及小中目标AP/AR100提升 |
| `v3-yolo26-native-pro6000x2-20260828-e26` | V3 | `runs/vision_pro6000_2gpu/yolo26_native/results.csv` | 26 | 14 | 第 14 轮为当前最佳点；第 15–26 轮疑似过拟合 / 平台期（人工复核） | 第 14→26 轮：train 总 loss 0.85329→0.75364（-11.7%）；val 总 loss 1.65832→1.85636（+11.9%）；mAP50-95 0.71543→0.69679（-2.6%） |
| `v4-yolo26-mnv4-pro6000x2-b320-20260828-e33` | V4 | `runs/vision_pro6000_2gpu/yolo26_mnv4/results.csv` | 33 | 13 | 第 13–33 轮出现明显后期过拟合 / 退化（人工复核） | 第 13→33 轮：train 总 loss 0.93642→0.59007（-37.0%）；val 总 loss 1.82827→2.04833（+12.0%）；mAP50-95 0.67479→0.63997（-5.2%） |
| `v5-yolo26-effv2s-pro6000x2-b64-noamp-20260830-e13` | V5 | `runs/vision_pro6000_20260830_noamp/yolo26_effv2s/results.csv` | 13 | 6 | 第 6 轮之后疑似过拟合（脚本诊断及人工复核）；不等同于证明收敛 | 第 6→13 轮：train 总 loss 1.01935→0.76886；val 总 loss 1.74486→2.17664；内部 mAP50-95 0.71459→0.69048；末 5 轮窗口 train loss -8.31%、val loss +6.64% |
## 8. Jetson 画像记录

| run_id | ID | Jetson 型号 | 精度模式 | batch | 延迟 P50 | 延迟 P95 | 吞吐 | 峰值内存 | 平均功耗 | 单帧能耗 | 状态 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 待填写 | V1 |  |  |  |  |  |  |  |  |  | 未运行 |
| 待填写 | V2 |  |  |  |  |  |  |  |  |  | 未运行 |
| 待填写 | V3 |  |  |  |  |  |  |  |  |  | 未运行 |
| 待填写 | V4 |  |  |  |  |  |  |  |  |  | 未运行 |
| 待填写 | V5 |  |  |  |  |  |  |  |  |  | 未运行 |

## 9. V1/V2 新检测头版本记录（2026-08-30）

| 实验角色 | 模型 ID / revision | 使用的检测头 | 数据与输入 | 正式训练状态 | 正式 AP / Jetson 画像 |
|---|---|---|---|---|---|
| V1（新） | `vgg19_ssd` / `classic_ssd3_v1` | TorchVision SSD MultiBox，C3/C4/C5 三尺度，每位置 4 默认框；无 neck | 同一 UA-DETRAC sequence split；416×416 | 2026-08-30完成16轮；单卡PRO6000、batch256×accumulation4、AMP；详见第5节 | 已测第8/16轮，选第16轮AP50-95=0.535540；Jetson未测量 |
| V2（新） | `resnet50_ssd` / `classic_ssd3_v1` | TorchVision SSD MultiBox，C3/C4/C5 三尺度，每位置 4 默认框；无 neck | 同一 UA-DETRAC sequence split；416×416 | 2026-08-30完成16轮；单卡PRO6000、batch256×accumulation4、AMP；详见第5节 | 已测第3/16轮，选第16轮AP50-95=0.541784；Jetson未测量 |

当前训练入口：`model_library/v1_vgg19_ssd/train.py`、`model_library/v2_resnet50_ssd/train.py`，使用各目录`train.yaml`；共享训练器为`tools/train_ssd.py`。原`vision_experiments/`配置已归入`archive/vision_legacy/configs/`，保留原训练路径作历史溯源。
统一评估入口：`tools/evaluate_ssd_coco.py`，仍使用共享 COCOeval。
旧 SimpleGrid checkpoint 不兼容新头，旧权重和实验记录保留，不迁移旧检测精度或运行时测量值。

### 9.1 新 SSD 本地链路验证（不是正式训练结果）

| 日期 | 模型 ID | 检测头 | 设备 / 输入 | 初始化 | 实际测试规模 | 结果 | 记录目录 |
|---|---|---|---|---|---|---|---|
| 2026-08-30 | `vgg19_ssd` | SSD MultiBox 三尺度 | CPU / 416×416 | 本地 ImageNet VGG-19；head 随机 | UA-DETRAC train 前 2 图 / val 前 2 图；1 epoch、1 次优化器更新 | train、val loss、best/last 保存及独立 COCO 评估入口通过 | `runs/vision_ssd_smoke_20260830/vgg19_ssd/` |
| 2026-08-30 | `resnet50_ssd` | SSD MultiBox 三尺度 | CPU / 416×416 | 本地 ImageNet ResNet-50；head 随机 | UA-DETRAC train 前 2 图 / val 前 2 图；1 epoch、1 次优化器更新 | train、val loss、best/last 保存及独立 COCO 评估入口通过 | `runs/vision_ssd_smoke_20260830/resnet50_ssd/` |

上述仅验证程序链路；两张验证图的 AP 不进入第 6 节正式指标，不据此判断收敛、模型强弱或性能排名。
新 SSD 测试及共享 COCO 数据测试共 12 项通过，包含旧同格双目标匹配、梯度、空图、BN 隔离、
权重恢复，以及训练中断后恢复与连续训练逐 tensor 完全一致的检查。
