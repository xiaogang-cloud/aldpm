# MCMC 单板压缩 baseline

这是论文 *MCMC: Multi-Constrained Model Compression via One-Stage Envelope Reinforcement Learning* 的工程迁移版。它只负责**搜索、生成并直接运行一个压缩模型**，不接入 ALDPM，也不承担节点调度。

正式归档文档见 `docs/baselines/mcmc/`：包含[方法与实现](../docs/baselines/mcmc/method.md)、
[统一评价指标](../docs/baselines/mcmc/evaluation.md)和[单板运行手册](../docs/baselines/mcmc/runbook.md)。

## 方法边界

1. Actor 逐层给出连续剪枝率，经最小通道数和 8 通道对齐后落到可执行动作。
2. 状态包含层序号/类型、输入输出通道、stride、kernel、权重规模、累计 FLOPs 降幅和上一层动作。
3. 每个 episode 完成全部层后，单板探针返回四维终局奖励：`[mAP@0.5:0.95, -FLOPs比, -平均推理延迟比, -峰值显存比]`。
4. Critic 使用多偏好向量的 convex-envelope target；Actor 始终沿用户锁定的偏好更新。满足硬约束的策略优先，再按偏好效用选择 `best_strategy.json`。
5. 搜索期间每个真实探针都留下物理 checkpoint；最终复制为 `MCMC/outputs/.../best_model.pt` 并直接运行，不交给 ALDPM。

## 文件

- `agent.py`：one-stage envelope MO-DDPG。
- `search_space.py`：论文的逐层状态与连续动作。
- `probe.py`：真实单板命令探针协议，以及仅供测试的 synthetic 探针。
- `search.py`：完整搜索、约束筛选、记录和 checkpoint。
- `benchmark_checkpoint.py`：直接运行并测量最终固定 checkpoint。
- `evaluate_events.py`：与 RL 共用的正式请求级 evaluator，聚合 E2E P95、SLA、能耗和整段 COCO mAP。
- `select_current_best.py`：从仓库已有完整验证物理压缩模型中选当前最高 AP 的启动候选；它不是新 MCMC 搜索结果。
- `configs/single_board.yaml`：单板配置模板。

## 先做 smoke test

从仓库根目录运行：

```bash
python -m unittest discover -s MCMC/tests -v
python -m MCMC.run_search --synthetic-smoke --episodes 5
```

synthetic 输出带有 `synthetic: true`，只能验证代码，严禁填入论文表格。

当前仓库已有压缩模型可先直接验收：

```bash
python -m MCMC.select_current_best
python -m MCMC.benchmark_checkpoint \
  --checkpoint model_library/pruning_models_final_20260831/models/yolo26_effv2s__p01__pruned.pt \
  --model-id yolo26_effv2s --input-size 640 --device cpu \
  --metrics-json model_library/pruning_models_final_20260831/validation/yolo26_effv2s__p01/metrics.json \
  --flops-g 76.369687232 --sla-ms 100
```

这一步只是“当前最好物理压缩模型”的直接运行验收。正式 MCMC baseline 必须由下面的真实探针重新搜索并在目标单板产出新的 `best_strategy.json`/checkpoint，不能把已有 P1 冒充成 MCMC 搜索结果。

正式四指标评估使用 `evaluate_events.py`。每行至少包含 `request_id`、
`e2e_latency_ms`、`inference_latency_ms`、`completed_frames`，可选
`energy_mj`。在线 mAP 必须再提供完整的 `coco_ground_truth_path` 和
`coco_detections_path`；没有 COCO 明细时结果保持 `null`，不会平均逐批 mAP。
有完整明细时，`online_coco_metrics` 会按模型库 canonical evaluator 的字段一次性
输出 `AP50_95 / AP50 / AP75 / AP_small-medium-large / AR_max1-10-100 /
AR_small-medium-large / images / ground_truth_boxes / detections`，并保存合并后的
COCO GT、detections 和 `metrics.json`。
传入的 detection 必须沿用模型库的 canonical 前处理：score 阈值 `0.001`、
ignored-region IoA `>=0.5` 的预测先过滤、每图最多保留 100 个预测；聚合器固定
`IoU=0.50:0.95` 和 `maxDets=[1,10,100]`。如果在线轨迹没有覆盖完整的 16,473 张
UA-DETRAC val，指标代表实际轨迹，不能伪装成模型库的完整 full-val 结果。

```bash
python -m MCMC.evaluate_events --events MCMC/outputs/requests.jsonl \
  --sla-ms 100 --output MCMC/outputs/system_metrics.json
```

## 接真实压缩探针

正式运行前要把 `configs/example_layers.json` 替换成所选检测器的真实、依赖安全的可剪层清单，并锁定同一块板、同一功耗模式、batch=1、相同精度、预热次数和验证集。`probe.command` 指向一个可执行程序；框架会追加：

```text
--request-json /path/request.json --result-json /path/result.json
```

请求中包含每层 `prune_ratio/removed_channels/kept_channels`。探针需要在独立副本上完成依赖感知物理剪枝、固定预算恢复训练、完整 validation、单板预热和测量，然后原子写出：

```json
{
  "map_50_95": 0.41,
  "latency_ms": 52.7,
  "flops_g": 48.2,
  "peak_memory_mib": 986.0,
  "checkpoint_path": "/absolute/path/to/episode_candidate.pt"
}
```

运行：

```bash
python -m MCMC.run_search --config MCMC/configs/single_board.yaml
```

默认 1500 episodes 与论文一致，但检测任务上每次完整恢复和验证会非常慢。本实现刻意不做并行评测或代理模型加速；可以先把 episodes 降到 50 跑通管线，再锁回正式预算。已有 `model_library/sourcecode/pruning/` 可复用依赖图和物理剪枝能力，但不要直接按名字剪检测头、残差输出、concat/split 或 attention 接口。

## 四个评价指标

最终比较表统一报告：`整段轨迹 COCO mAP@0.5:0.95 ↑ / 请求 E2E P95 ms ↓ / SLA 违反率 ↓ / 增量 Energy/frame mJ ↓`。E2E 从请求进入系统开始，覆盖排队、传输、模型加载/预热与推理，直到检测结果返回；SLA 违反率的分母只包含实际完成的请求；Energy/frame 用整段测试的增量板级能耗除以实际完成帧数。四项指标由 `evaluate_events.py` 一次性聚合，MCMC 与 RL 使用相同实现和锁定的 SLA。平均推理延迟、FLOPs 与峰值显存保留为压缩策略诊断，不替代这四个主指标。

正式能耗实验需要先测同一功耗模式下的空闲板级功耗并传入 evaluator/运行参数；未采到 `tegrastats` 或未提供完整 COCO 明细时，对应指标输出 `null`，不会用估计值补齐。

## 公平性说明

baseline 可以朴素、低效，但不能故意欠训练、缩短验证集、给它不同输入或伪造较差指标。这里不添加在线调度能力，保持 MCMC 原论文“离线压缩后直接推理”的边界。
