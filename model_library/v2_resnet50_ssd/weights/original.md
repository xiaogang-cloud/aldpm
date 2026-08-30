# 原权重：V2 / resnet50_ssd

库内文件统一命名为 `original.pt`，指本实验原始训练checkpoint，**未剪枝、未量化、未重新序列化**，不是ImageNet/COCO初始化权重。下面保留原文件名与来源说明；库内模型代码为 `../model.py`，评测数据为 `../validation/`，训练记录为 `../training/`。下载及SHA通过前不会创建完整 `original.pt`，状态见全库检查命令。原权重SHA为 `81f4249e596d0a68dc12108bd507e8b02e144b20e0fb72827ad7852d85fb3d03`。

# V2 ResNet-50 SSD：已评测候选中按 COCO AP50-95 选定的权重

## 文件与选择依据

- 文件：`resnet50_ssd_epoch16_selected_coco.pt`；PyTorch 完整 checkpoint，非 TorchScript/ONNX/TensorRT。
- 原文件：服务器 `runs/vision_ssd_pro6000_b256_ampfix_20260830/resnet50_ssd/last.pt`，第 **16** 轮（内部 epoch=15）。
- SHA-256：`81f4249e596d0a68dc12108bd507e8b02e144b20e0fb72827ad7852d85fb3d03`。
- 文件大小：291,840,423 bytes。
- 只比较了第3轮 `best.pt` 与第16轮 `last.pt`：COCO AP50-95 分别为 **0.5125196159043783 / 0.5417840464118063**，第16轮高 **2.9264430507428 个百分点**。
- “选定”仅指这两个已评测候选中的主指标更优，不能宣称全部16轮中 AP 最优。第3轮仍是训练器按 validation loss 选出的 best；没有改写服务器 best.pt。

## 模型与实际训练

- Run ID：`v2-resnet50-ssd-pro6000-b256-ampfix-20260830-e16`。
- 模型：`resnet50_ssd`，revision `classic_ssd3_v1`，单类别 vehicle（背景0、车辆1）。
- 结构：ResNet-50 layer2/layer3/layer4 + 三尺度 TorchVision SSD MultiBox；无 FPN/PAN；不是历史 SimpleGrid，也不是官方 SSD300。
- 输入：RGB [0,1] 原图；模型内部 ImageNet normalization、resize 至416×416及框坐标恢复。
- 训练：2026-08-30，16轮正式训练（不含完整1轮smoke）；从离线 ImageNet backbone 重新初始化，SSD head Xavier随机，不续跑smoke。
- 每模型1×RTX PRO 6000 Blackwell Server Edition 96GB；V2独占物理GPU1，与V1各占一卡并行，**非DDP**。
- batch256、梯度累积4、名义effective batch1024；AdamW LR0.0003、weight decay0.0001、betas0.9/0.999；warmup3、cosine、最低LR比例0.03。
- AMP FP16（init scale1024）、TF32开启；seed42；梯度裁剪10；patience20/min delta0.0001；每轮checkpoint保留。
- 16轮共1056次成功且非零梯度更新，0次溢出；训练正常退出0。
- 实际环境：torch2.8.0+cu128 / torchvision0.23.0+cu128；不同于最初本地2.6/0.21测试依赖。
- 源码：本地dev基线`a6b24a0a3086cdb38d4010f546bc2aa676bdc22a`上的未提交SSD/AMP修复快照；准确文件哈希以训练`provenance.json`和评测`state.json`为准，不能只用该commit重建。

## 统一 COCO validation

| 指标 | 原始值 |
|---|---:|
| AP50-95 | 0.5417840464118063 |
| AP50 | 0.7961411604909036 |
| AP75 | 0.6348624303506513 |
| AP_small | 0.31091508861831824 |
| AP_medium | 0.542873132807088 |
| AP_large | 0.6894360395649766 |
| AR100 | 0.6503666436486797 |

- 完整固定val：16,473张图、121,644个GT，665,445个保留预测；未使用test。
- FP32 GPU推理，416×416；conf0.001、NMS0.5、NMS前topk1000；ignored IoA≥0.5过滤；COCO IoU0.50:0.95，maxDets[1,10,100]。
- 评测起始2026-08-30 20:59:35（北京时间），187.4407秒，退出0。
- 共享 evaluator 最近commit：`ba9582b`；SSD adapter/入口为未提交快照，入口SHA-256 `e9c2271747460245061f73622cceb73f1c876ae3b876ff6d6f9a61498e603d5a`。
- metrics SHA-256：`9f3ce1723555cc7a0e188c155cbd111c832f77f4d7d25a70adc556ea63d813cb`。
- GT SHA-256：`f8cd5f984df93b58e4d134f7e90d52132cc568db2ff132801f983077337ebb28`。
- detections SHA-256：`d3c4dc0c3fe0b5bd3ed2d887b93c20a810cb5f07c27d6550b19b89973bae0a22`。

本地原始结果：`runs/vision_ssd_pro6000_b256_ampfix_20260830/resnet50_ssd/validation_coco_last_epoch016_20260830/`。
本地训练日志/配置/溯源：上述模型目录的`metrics.jsonl`、`config.yaml`、`provenance.json`。
双候选对比与哈希清单：`runs/v2_coco_compare_20260830/state.json`。

## 加载

在项目根目录和匹配的SSD环境中：

```python
from pathlib import Path
from model_library.vision_eval.ssd import load_checkpoint

model, checkpoint = load_checkpoint(
    Path("model_library/v2_resnet50_ssd/weights/original.pt"),
    device="cuda:0",
)
```

必须通过当前经典SSD实现加载，不可使用`ultralytics.YOLO(...)`或旧SimpleGrid加载器。文件包含optimizer/scheduler/scaler等恢复状态，但改名不绕过训练器对resume配置及provenance一致性的检查。

## 解释边界

第3→16轮val loss从2.56031557升至3.49842371，但COCO AP50-95、AP75、小中目标AP及AR100提升；AP50和大目标AP下降。因此不能把loss预警直接写成整体检测AP退化，也不能宣称所有指标都更好。
