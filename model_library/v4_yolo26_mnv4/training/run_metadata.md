# V4 yolo26_mnv4 正式运行元数据

- Run ID：`v4-yolo26-mnv4-pro6000x2-b320-20260828-e33`
- 开始时间：2026-08-28 16:58:38 +08:00
- 状态：训练与 canonical validation 已完成
- 源分支：`codex/dev_yolo26_mnv4`
- 源 commit：`cb7155c0ce4b3e35d860fa0c4be94fe833276b18`
- timm commit：`9a5261e31b3b5128526eb2658333b4c0a54464ae`
- Ultralytics commit：`4b39631bbd59ebc9fb71d2fc524549809b278a1e`
- 训练入口：`tools/train_yolo_l20.py`，含项目自定义 registry 的 DDP bootstrap 补丁
- 配置：`vision_experiments/yolo26_mnv4_pro6000_2gpu.yaml`
- 配置 SHA-256：`5ab7f93dcd4a549b186d4b9c5ee43fe7fa334577913fe4b91ac53dcd51957166`
- 预训练 backbone：`pretrained_weights/mobilenetv4_conv_medium.e500_r256_in1k.safetensors`
- 预训练权重 SHA-256：`35ca23dc46c0075d9acdcab06d30e5395c4d97e422d8cb5e5e627823aeb7c1fa`
- 数据划分：seed `20260828`，validation fraction `0.2`，train 67,318 images，val 16,473 images
- 训练：计划 35 epochs，实际 33 epochs 后 early stopping；AdamW，LR `0.001`，cosine，warmup 3，patience 20，AMP/TF32
- Batch：global 320，160/GPU，accumulation 1，nominal batch 320
- Batch smoke：完整 1 epoch 用时 232.49 s，峰值 74.9 GiB/GPU；batch 256 为 237.888 s，batch 384 为 248.114 s
- Checkpoint 周期：`save_period=10`，同时滚动更新 `best.pt` 和 `last.pt`
- 日志：`runs/vision_pro6000_2gpu/yolo26_mnv4.launch.log`
- Results：`runs/vision_pro6000_2gpu/yolo26_mnv4/results.csv`
- 训练进程：PID 12244，已正常退出
- 最佳 checkpoint：第 13 轮 `best.pt`，SHA-256 `3ed8862fc0064d860cd072c4c410a71d277ebe8061a3c51317b6a6fc0df5b8b6`

## Canonical validation

- 时间：2026-08-28 22:24–22:27 +08:00
- 数据：固定 val manifest，16,473 images，121,644 GT boxes；未使用 test
- 结果：162,618 detections；AP50-95 `0.633870`；AP50 `0.860892`；AP75 `0.756597`；AR100 `0.682030`
- 产物目录：`runs/vision_pro6000_2gpu/yolo26_mnv4/validation_coco/`
- metrics SHA-256：`ebc7806acb12150f309652fc5027efd08791d0a42f112c3d746f4d35cba768c0`

## GPU

- GPU 0：NVIDIA RTX PRO 6000 Blackwell Server Edition，97,887 MiB，UUID `GPU-0073ccbf-9f23-11f4-329e-01b2d17f317e`
- GPU 1：NVIDIA RTX PRO 6000 Blackwell Server Edition，97,887 MiB，UUID `GPU-67fdc722-69cd-8ac9-cadb-e027734a1ee2`

## 启动命令

```bash
YOLO_CONFIG_DIR=/root/autodl-tmp/aldpm/.ultralytics \
YOLO_OFFLINE=1 \
ALDPM_SKIP_AMP_CHECK=1 \
PYTHONUNBUFFERED=1 \
NCCL_DEBUG=WARN \
nohup /root/miniconda3/bin/python tools/train_yolo_l20.py \
  --config vision_experiments/yolo26_mnv4_pro6000_2gpu.yaml \
  --device 0,1 \
  > runs/vision_pro6000_2gpu/yolo26_mnv4.launch.log 2>&1 &
```
