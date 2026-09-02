# 安装、推理和重新验证

> Git提交范围：源码、测试、当前训练配置、依赖锁与五个模型身份manifest。日志（包括其README）、权重、COCO输出、运行状态、历史记录/快照和本地服务器下载工具均不追踪；这些文件仍保存在本机。仅克隆Git不会包含50档实验交付，文中产物链接需要本地文件。

以下命令在仓库根目录执行。根目录 `train.py` / `infer.py` 属于PPO调度器，不是视觉模型入口。所有正式训练/全量验证都应使用GPU；本次整理没有重跑训练。

## 环境

实际训练服务器：torch `2.8.0+cu128`、torchvision `0.23.0+cu128`；YOLO环境另有Ultralytics `8.4.130`、timm `1.0.29.dev0`。timm源码基线为`9a5261e31b3b5128526eb2658333b4c0a54464ae`。服务器Ultralytics含补丁，不能把只安装同版本号当作逐字节可复现。

- 当前本地`.venv`验收环境：torch2.8.0、torchvision0.23.0、ultralytics8.4.130、timm1.0.29；依赖见`model_library/runtime/configs/environment/requirements-pruning-local.txt`。这是CPU单图验收环境，不冒充带补丁的训练服务器。
- 重跑SSD需匹配torch/torchvision、PyYAML、safetensors、Pillow、pycocotools；初始测试依赖见`model_library/runtime/configs/environment/requirements-ssd.txt`，实际训练版本以每组provenance为准。
- YOLO需上述实际依赖及本仓库V4/V5注册代码。加载旧权重前由`model_library.compat.register_legacy_checkpoint_modules(model_id)`注册历史pickle别名；模型库推理/验证入口已自动处理，不需要恢复根目录`vision_models`。
- 训练初始化权重仍在 `model_library/pretrained_weights/`，与不可变 `model_library/pretrained_weights/pretrained_weights.lock.json` 对照。没有这些权重时应明确报缺失，不临时从公网下载替代品。
- 本次清理不自动安装依赖、不修改全局Python、不移除服务器补丁。

## 原权重先验收

```bash
python model_library/sourcecode/tools/sync_model_library.py
python model_library/sourcecode/tools/sync_model_library.py --check-only
```

缺失文件返回2，SHA不符报错且保留现场；只有完整权重才生成 `weights/original.pt`。当前源码和配置可由Git恢复，日志仅保存在本地，未进Git的大文件需要下载manifest恢复；备份commit本身不包含数据集与大权重。

## 单图推理

```bash
python model_library/sourcecode/v2_resnet50_ssd/infer.py \
  --image /absolute/path/car.jpg --device cuda:0 --output /tmp/v2_prediction.json
python model_library/sourcecode/v4_yolo26_mnv4/infer.py \
  --image /absolute/path/car.jpg --device 0 --output /tmp/v4_prediction.json
```

输出原图xyxy坐标、score、车辆label=1；默认score .25是展示阈值，不是COCO评测阈值。输出已有时拒绝覆盖。默认`--level 0`加载统一归档原始副本；`--level 1`至`--level 9`加载对应剪枝档。也可显式`--checkpoint`，清单以外的可信文件必须提供`--sha256`；不能替换当前原权重文件。

## 统一COCO验证

```bash
python model_library/sourcecode/v2_resnet50_ssd/validate.py \
  --device cuda:0 --output-dir model_library/logs/revalidation/v2_new
python model_library/sourcecode/v4_yolo26_mnv4/validate.py \
  --device 0 --output-dir model_library/logs/revalidation/v4_new
```

默认固定 `datasets/UA-DETRAC/derived/manifests/val.jsonl`，不提供test或limit选项，不允许CPU全量评测。输入manifest的绝对路径可随机器改变，但序列、帧顺序、尺寸、全部GT/ignored标注必须匹配指纹。已核对本机/服务器语义SHA相同：`6fca9eac57f74b8b98d56c1cfc58f50e01f85bce0154d85933460ac795b4a241`。该指纹不等于图像文件内容SHA；图像本体仍必须保持不变。

SSD416/NMS.5、YOLO640/end-to-end；共同score .001、ignored IoA .5、COCO .50:.95/maxDets100。真正评分仍调用原有 `model_library/sourcecode/tools/evaluate_ssd_coco.py` / `model_library/sourcecode/tools/evaluate_yolo_coco.py` 与 `vision_eval`，不复制五套评分逻辑。

## 重跑训练

```bash
python model_library/sourcecode/v1_vgg19_ssd/train.py --device cuda:0
python model_library/sourcecode/v2_resnet50_ssd/train.py --device cuda:1
python model_library/sourcecode/v5_yolo26_effv2s/train.py --device 0,1
```

只在明确决定重新训练时执行。V1/V2单卡，V3–V5可DDP；默认输出 `model_library/logs/runs/`，非空时拒绝启动。需要调整时复制 `train.yaml` 到新配置，通过 `--config` 指定；更改batch/AMP/轮数就是新实验，不能覆写本次记录。
