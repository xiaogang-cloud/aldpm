# V5 EfficientNetV2-S + YOLO26 正式训练

- 用户授权：2026-08-30，正式训练16轮；本次独立启动V5，不自动启动V1/V2或旧队列。
- 状态：2026-08-30 18:32（北京时间）按用户要求主动停止；已完成13/16轮，不是正常跑满或训练器early stopping。向torchrun PID21251发送SIGTERM，训练退出码1为人为停止结果；18:32:55确认训练进程及GPU占用均已清理。
- 启动：2026-08-30T16:38:13+08:00，nohup壳PID18651。
- 项目：`/root/autodl-tmp/aldpm`；GPU0,1，2×RTX PRO6000 Blackwell Server Edition，PyTorch DDP。
- 配置：`vision_experiments/yolo26_effv2s_pro6000_2gpu_e16_b64_noamp.yaml`；SHA256 `35a3f6c20a69b7e666af708f41dd8621f0424550eeeceae111efbd3175d2eacf`。
- 配方：global batch64 / 每卡32，nbs128（梯度累积由训练器调度），AMP关闭，TF32开启，640px，AdamW lr0.001，warmup3，cosine，seed42，patience20；正式16轮，最后10轮关闭mosaic，save_period1。
- 初始化：从离线ImageNet-1K backbone重新开始；不续跑smoke，不加载其best或last。
- 权重：`pretrained_weights/efficientnet_v2_s-dd5fe13b.pth`；SHA256 `dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74`。
- 模型来源：已上传的 `codex/dev_yolo26_effv2s@834d982062cd23e0e577d9feecc5e6ec7bdb993b` 快照；服务器不是Git工作区。
- 本地训练入口：dev工作区 `tools/train_yolo_l20.py`；SHA256 `430d568a7027c927c713132eab5cdacc3666d5c5331202387ad597e6e8e0df6c`，启动前与服务器一致。工作区有其他未提交改动，本次未覆盖或提交。
- 运行依赖：Python3.12.3、torch2.8.0+cu128、Ultralytics8.4.130；Ultralytics服务器代码有已有补丁，不能当作纯净上游提交。
- 固定数据：train67318 / val16473；val GT121644；split.json SHA256 `51cb306e6eb1d02da75d5b2ab13dbf216368923c9c984710e1d894b3f723d749`。不用test。
- 命令：`/root/miniconda3/bin/python tools/train_yolo_l20.py --config vision_experiments/yolo26_effv2s_pro6000_2gpu_e16_b64_noamp.yaml --device 0,1`。
- 环境：CUDA_VISIBLE_DEVICES=0,1，YOLO_CONFIG_DIR=/root/autodl-tmp/aldpm/.ultralytics，YOLO_OFFLINE=1，HF_HUB_OFFLINE=1，PYTHONUNBUFFERED=1，NCCL_DEBUG=WARN。
- 远端日志：`runs/v5_train_e16_b64_noamp_20260830.log`；退出码见同名`.exit`。
- 远端输出：`runs/vision_pro6000_20260830_noamp/yolo26_effv2s`，results.csv和weights。
- 前置smoke：`runs/smoke_pro6000_20260830_b64_noamp/yolo26_effv2s`，完整1轮退出0；所有CSV值有限，best/last ZIP CRC通过。
- 最终训练记录：13轮，CSV累计6817.74秒；best为第6轮（checkpoint内部epoch5），last为第13轮；epoch0.pt至epoch12.pt均保留。第6轮内部mAP50-95为0.71459，第13轮为0.69048。后续train loss下降、val cls loss上升且AP未超过第6轮，存在过拟合趋势，不能仅据此宣称已证明收敛。
- best.pt SHA256：`39285d77d53721fb4058c6496285dd5e6a9e39819d16971db5c669151c392b5c`；验证前ZIP CRC通过、保存张量均有限。
- 监控：现有aldpm-v5-v1-v2，每5分钟只读检查；不自动改参、重启或运行下一个实验。
- 注意：已有服务器checkpoint保存逻辑含非有限EMA修复与nan_to_num，保存后权重有限不能证明训练全程没有异常；须同时审查原始loss与日志。
- 评测：逐轮为内部val，不冒充canonical COCO指标填写共同实验表。

## 统一 COCO val

- 用户授权停止后立即验证；2026-08-30T18:33:45+08:00通过nohup启动，壳PID24996，评测PID24998；GPU0，非CPU推理。
- 状态：2026-08-30T18:38:09+08:00完成，退出码0，总耗时264秒；三份JSON完整，16473图、121644个GT、190056个预测框已核验。
- run_id：`v5-yolo26-effv2s-pro6000x2-b64-noamp-20260830-e13`，对应本目录本次正式训练及其best评测。
- 正式COCO结果：AP50-95=0.6757805638173322，AP50=0.8839711279958579，AP75=0.8026745583995728，AP_small=0.401120959974076，AP_medium=0.6551650236327283，AP_large=0.7781684813309766，AR100=0.7228593272171253。
- metrics.json SHA256：`1d3b52dcb01e65be8b012b114d7560a75aef4835614efbc0f669ad06dcdc78ff`。
- 评测源码：共享COCO evaluator最后提交`ba9582b`；本地与服务器三文件SHA256一致：`tools/evaluate_yolo_coco.py`=`81e8f6f05e534d3508a5b91b4fd29babf3c0ce1c3d789622abb8a0330dbd380a`，`vision_eval/coco_detection.py`=`343e0e6693e3bb2a0e161682939fe8142268d66310e74c257ea247f10b677633`，`vision_eval/detrac.py`=`faa055511db7006c35333075d85e5f464747daa83e8e9b54fbd98c9f43136787`。
- 命令：`/root/miniconda3/bin/python tools/evaluate_yolo_coco.py --manifest UA-DETRAC/derived/manifests/val.jsonl --checkpoint runs/vision_pro6000_20260830_noamp/yolo26_effv2s/weights/best.pt --model-id yolo26_effv2s --output-dir runs/vision_pro6000_20260830_noamp/yolo26_effv2s/validation_coco --device 0 --image-size 640 --score-threshold 0.001 --nms-iou 0.5 --ignore-ioa 0.5 --max-detections 100`。
- 日志：`runs/v5_val_coco_20260830.log`；退出码：`runs/v5_val_coco_20260830.exit`。
- 使用第6轮best，不用last、不用test；固定val16473图、121644GT，COCO IoU0.50:0.95、maxDets100。YOLO26 end2end路径跳过传统NMS，传入nms-iou0.5不代表该路径执行NMS。
- 产物：`validation_coco/metrics.json`、`ground_truth.coco.json`、`detections.coco.json`。该脚本逐图推理不打印实时进度，日志暂时静默不是单独的故障证据。
- 现有监控aldpm-v5-v1-v2已切换为每5分钟只读检查本次验证；不启动V1/V2或旧队列。
