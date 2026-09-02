# MCMC 与 RL 统一评价指标

一轮调度或一轮固定 MCMC 模型测试结束后，正式报告四类系统指标。其中在线检测精度
不仅包含 AP50:95，而是保存模型库使用的完整 COCO AP/AR。

| 指标组 | 正式字段 | 回答的问题 | 趋势 |
|---|---|---|---|
| E2E 延迟 | `e2e_p95_ms`，辅报 `e2e_mean_ms` | 大部分请求最慢要等多久 | 越低越好 |
| 在线 COCO | `online_coco_metrics` | 实际轨迹检测得准不准、漏检多不多 | AP/AR 越高越好 |
| SLA | `sla_violation_rate_pct` | 已完成请求中有多少超时 | 越低越好 |
| 能耗 | `energy_per_frame_mj` | 实际完成一帧额外消耗多少能量 | 越低越好 |

## E2E 延迟

计时从请求 `dispatch` 开始，到检测结果返回结束，覆盖排队/等待、传输、模型加载或
预热、推理和结果返回。每个请求保存 `e2e_latency_ms`，整轮使用所有已完成请求的样本
计算平均值和 P95：

```text
e2e_p95_ms = percentile(completed_request_e2e_samples, 95)
```

`inference_latency_ms` 只表示模型推理时间，不能替代 E2E。RL 的逐请求样本保存在
`inference_steps.csv`；MCMC 的逐请求样本保存在输入 evaluator 的 `requests.jsonl`。

## 完整在线 COCO

整段轨迹的 GT 和 detections 先合并，再统一执行一次 COCOeval；不能计算每批 mAP 后
简单平均。输出与模型库 `vision_eval/coco_detection.py` 对齐：

```text
AP50_95, AP50, AP75,
AP_small, AP_medium, AP_large,
AR_max1, AR_max10, AR_max100,
AR_small, AR_medium, AR_large,
images, ground_truth_boxes, detections
```

固定评分口径：

- bbox IoU：`0.50:0.95`。
- `maxDets=[1,10,100]`。
- score threshold：`0.001`。
- prediction 自身面积被 ignored region 覆盖的 IoA `>=0.5` 时，在 COCOeval 前过滤。
- 每张图最终最多保留 100 个预测。

`online_map_50_95` 是 `online_coco_metrics.AP50_95` 的兼容别名。若某个已完成请求缺失
COCO artifact，完整在线指标返回 `null`，同时由 `coco_coverage_pct` 暴露覆盖率，不用
不完整数据冒充整段轨迹。

在线轨迹没有完整覆盖 UA-DETRAC val 的 16,473 张图时，这些值代表实际系统轨迹，
不能标成模型库 full-val 结果。

## SLA 违反率

SLA 必须在实验开始前锁定。只有实际完成至少一帧的请求进入分母：

```text
sla_violation_rate_pct =
    100 * count(e2e_latency_ms > sla_ms) / completed_requests
```

队列长度只保留为 `queue_violation_proxy` 诊断量，不再作为真实 SLA violation。

## Energy/frame

Jetson 使用 `tegrastats` 的 `VDD_IN`，旧平台兼容 `POM_5V_IN`。功耗采样从 dispatch 前后
开始，结果返回后停止：

```text
incremental_power_mw = max(0, measured_power_mw - idle_power_mw)
energy_per_frame_mj = trajectory_incremental_energy_mj / completed_frames
```

实验前必须在相同 nvpmodel/频率/散热设置下测量空闲板级功耗。没有传入空闲功耗时，
结果标为 `total_VDD_IN`；完全没有 `tegrastats` 时返回 `null`。只要有一个已完成请求缺少
功耗，整轮正式 Energy/frame 返回 `null`，并报告 `energy_coverage_pct`。

## 一轮输出结构

```json
{
  "requests_total": 100,
  "requests_completed": 100,
  "completed_frames": 1000,
  "e2e_mean_ms": 82.3,
  "e2e_p95_ms": 121.7,
  "inference_mean_ms": 45.2,
  "sla_ms": 150.0,
  "sla_violations": 3,
  "sla_violation_rate_pct": 3.0,
  "energy_coverage_pct": 100.0,
  "energy_mj": 84000.0,
  "energy_per_frame_mj": 84.0,
  "coco_coverage_pct": 100.0,
  "online_map_50_95": 0.67,
  "online_coco_metrics": {
    "AP50_95": 0.67,
    "AP50": 0.88,
    "AP75": 0.79,
    "AP_small": 0.40,
    "AP_medium": 0.64,
    "AP_large": 0.79,
    "AR_max1": 0.11,
    "AR_max10": 0.59,
    "AR_max100": 0.71,
    "AR_small": 0.50,
    "AR_medium": 0.69,
    "AR_large": 0.83,
    "images": 16473,
    "ground_truth_boxes": 121644,
    "detections": 206498
  },
  "online_map_source": "global_coco_trajectory"
}
```

表中数字只是结构示例，不是本实验测量值。
