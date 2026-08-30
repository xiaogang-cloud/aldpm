# 原权重：V1 / vgg19_ssd

库内文件统一命名为 `original.pt`，指本实验原始训练checkpoint，**未剪枝、未量化、未重新序列化**，不是ImageNet/COCO初始化权重。下面保留原文件名与来源说明；库内模型代码为 `../model.py`，评测数据为 `../validation/`，训练记录为 `../training/`。下载及SHA通过前不会创建完整 `original.pt`，状态见全库检查命令。原权重SHA为 `08a369407e1ae89f8c0df50e0b0facb90abd2606ec46793ab4670d2ac8eace54`。

# V1 VGG-19 + classic SSD：第16轮选定权重

- 文件：`vgg19_ssd_epoch16_selected_coco.pt`，原始完整checkpoint，243,676,782 bytes。
- SHA-256：`08a369407e1ae89f8c0df50e0b0facb90abd2606ec46793ab4670d2ac8eace54`。
- 来源：远端SSD快照 `runs/vision_ssd_pro6000_b256_ampfix_20260830/vgg19_ssd/last.pt`；第16轮，内部epoch15。
- 模型：`vgg19_ssd` / `classic_ssd3_v1`，VGG-19 pool3/4/5 + 三尺度SSD MultiBox，无neck，不是历史SimpleGrid或官方SSD300。
- 选择依据：第8轮loss-best AP50-95=0.5273053805708041，第16轮=0.5355395522932095；仅为已评测两候选中更优，未覆盖全部轮次。

## 实际训练

16轮，从离线ImageNet VGG-19初始化、SSD头随机，不续跑smoke。单卡RTX PRO6000 GPU0，与V2各占一卡并行，非DDP；416输入，batch256、accumulation4、名义effective1024；AMP FP16 init scale1024、TF32，AdamW LR0.0003/WD0.0001，warmup3/cosine，seed42。1056次有效更新、0次溢出，正常退出。

实际torch2.8.0+cu128 / torchvision0.23.0+cu128；源码为dev@a6b24a0上的未提交SSD/AMP修复快照。准确哈希以模型目录`provenance.json`和`runs/v1_last_gpu1_20260830/state.json`为准，不能只依赖基线commit重建。

## 统一 COCO val

| AP50-95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AR100 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5355395522932095 | 0.8311734448765248 | 0.6164920712539257 | 0.30977226593259305 | 0.5044987795349292 | 0.6871948474229236 | 0.6170489296636086 |

完整val16,473图、121,644GT、1,334,422预测；416 FP32、conf.001、NMS.5、topk1000、ignored IoA.5、COCO IoU.50:.95、maxDets100。未使用test。2026-08-30 21:13:12–21:16:47（北京时间）物理GPU1评测214.7973秒，退出0；评测GPU不同于训练GPU。

原始三份JSON目录：`runs/vision_ssd_pro6000_b256_ampfix_20260830/vgg19_ssd/validation_coco_last_epoch016_gpu1_20260830/`。metrics SHA-256：`ea7d3b67a0aa59624245429fb61774dcbbcd1da8103d235f99741c048467b273`。全部文件哈希见交付manifest；下载未完成时不把partial当成完整权重。

加载使用当前项目 `model_library.vision_eval.ssd.load_checkpoint(Path(...), device="cuda:0")`，不能用Ultralytics或SimpleGrid加载器。文件保持原始checkpoint格式，未转ONNX/TRT；本地实际加载检查待完整下载后记录。
