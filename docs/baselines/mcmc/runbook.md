# MCMC 单板运行手册

所有命令从仓库根目录执行。正式实验使用项目环境，并先确认 `torch`、`pycocotools` 和
目标板 `tegrastats` 可用。

## 1. 本地代码验收

```bash
.venv/bin/python -m pytest -q tests MCMC/tests
.venv/bin/python -m MCMC.run_search --synthetic-smoke --episodes 5
```

synthetic 只验证搜索和文件协议，不产生论文指标。

## 2. 当前物理模型 smoke

```bash
.venv/bin/python -m MCMC.select_current_best
.venv/bin/python -m MCMC.benchmark_checkpoint \
  --checkpoint model_library/pruning_models_final_20260831/models/yolo26_effv2s__p01__pruned.pt \
  --model-id yolo26_effv2s \
  --input-size 640 \
  --device cpu \
  --metrics-json model_library/pruning_models_final_20260831/validation/yolo26_effv2s__p01/metrics.json \
  --flops-g 76.369687232 \
  --sla-ms 100
```

`benchmark_checkpoint.py` 的 E2E scope 是 network-forward-only，只用于加载和性能 smoke，
不能替代上板请求级 E2E。

## 3. 真实 MCMC 搜索

1. 用真实依赖安全的可剪层替换 `MCMC/configs/example_layers.json`。
2. 在 `MCMC/configs/single_board.yaml` 中设置真实 `probe.command`、搜索预算和硬约束。
3. 锁定目标板功耗模式、精度、输入尺寸、batch、预热和恢复训练预算。
4. 运行：

```bash
.venv/bin/python -m MCMC.run_search --config MCMC/configs/single_board.yaml
```

先用约 50 episodes 验证完整链路；正式预算再按实验设计锁定。最终候选必须同时具备
`best_strategy.json`、物理 `best_model.pt` 和可追溯探针记录。

## 4. 上板请求事件格式

目标板用最终固定 MCMC 模型跑测试轨迹。每个请求向 `requests.jsonl` 写一行：

```json
{
  "request_id": "req_0001",
  "node_id": 0,
  "model_id": 0,
  "e2e_latency_ms": 83.2,
  "inference_latency_ms": 44.1,
  "completed_frames": 10,
  "energy_mj": 821.4,
  "coco_ground_truth_path": "MCMC/outputs/events/req_0001.gt.json",
  "coco_detections_path": "MCMC/outputs/events/req_0001.det.json"
}
```

也支持内联 `coco_ground_truth` 和 `coco_detections`。COCO detection 必须已经使用统一
score threshold 和 ignored-region 规则过滤。

E2E 必须在请求进入系统时开始计时，不能用模型 forward time 填充。`energy_mj` 应是
该请求窗口内扣除空闲功耗后的增量板级能耗。

## 5. 正式聚合

```bash
.venv/bin/python -m MCMC.evaluate_events \
  --events MCMC/outputs/requests.jsonl \
  --sla-ms 100 \
  --output MCMC/outputs/system_metrics.json \
  --coco-output-dir MCMC/outputs/online_coco
```

产物：

```text
MCMC/outputs/requests.jsonl
MCMC/outputs/system_metrics.json
MCMC/outputs/online_coco/ground_truth.coco.json
MCMC/outputs/online_coco/detections.coco.json
MCMC/outputs/online_coco/metrics.json
```

RL 调度每轮对应保存：

```text
inference_steps.csv
episode_N/system_metrics.json
episode_N/coco/ground_truth.coco.json
episode_N/coco/detections.coco.json
episode_N/coco/metrics.json
summary.txt
```

## 6. 正式验收清单

- MCMC 和 RL 使用相同目标板、数据顺序、输入和 SLA。
- 两边的 `coco_coverage_pct`、`energy_coverage_pct` 均为 100%。
- `images`、`ground_truth_boxes` 与预定测试轨迹相符。
- E2E 样本数量等于已完成请求数。
- 能耗标记为 `incremental_VDD_IN`，并记录空闲功耗测量值。
- 输出包含完整 12 项 COCO AP/AR，而不只有 AP50:95。
- 正式表至少报告 3 次独立重复的 mean ± std。
- 不把 synthetic、CPU smoke 或 forward-only latency 填入正式主表。
