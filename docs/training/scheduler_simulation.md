# PPO 调度 simulation 与 Orin Nano 训练

## 实验单位

真实系统包含3块 Jetson Orin Nano。每个检测模型族单独训练一个 PPO scheduler；该策略
在每一步从30个联合动作中选择一个：

```text
(node 0, P00-P09), (node 1, P00-P09), (node 2, P00-P09)
```

五个模型族对应 `configs/scheduler_catalogs/` 下五份10档catalog。预上板的
`simulation_latency_ms` 只是MAC派生代理；`latency_ms`、`energy_per_frame_mj` 和
`profile_device` 必须在 Orin Nano profile 后替换，代理值不能写入论文表格。

## 两种 simulation profile

- `homogeneous`：三节点基础性能一致、背景扰动较小，用于确定性smoke和恢复微调检查。
- `domain_randomized`：每个episode随机化节点速度、带宽、背景负载、功耗、冷启动和请求
  压力，用于正式预训练，减少sim-to-real差距。

两者与 `RealDeployEnv` 共享状态字段：GPU、内存、带宽、queue、load history、pressure、
10模型候选特征和最近4次节点性能。模型候选中的延迟按SLA归一化。

## 最新训练目标

- utility：模型库预先测得的 `AP50_95`，不在线偷看GT。
- latency：请求级E2E，用于utility衰减和延迟penalty。
- violation：`E2E > SLA`。
- cost：`Energy/frame / energy_reference_mj_per_frame`。
- 内存和queue：只作为状态与诊断量。
- 完整COCO AP/AR：一轮结束后评价，不作为dispatch时输入，避免标签泄漏。

pressure 不再由剩余视频帧或 `tick_delay` 推导，而是：

```text
pressure = backlog_frames / (EMA_processing_fps * pressure_window_seconds)
```

真机的 `EMA_processing_fps` 来自实际完成帧数/实际请求耗时；simulation 的一步时长为
`max(min_scheduling_interval, synthetic_E2E)`，因此慢模型会带来更多到达帧并降低近期处理
容量。domain-randomized profile 每个episode随机化初始pressure和到达负载，覆盖低压、临界和
过载状态。

当前逐请求reward为：

```text
4.0 * AP50_95 * (1 - pressure)
+ 2.0 * pressure * (1 - min(inference_latency / SLA, 1))
- 0.2 * min(E2E / SLA, 3)
- 0.15 * min(Energy/frame / energy_reference, 3)
- 0.5 * I(E2E > SLA)
```

这些系数是 simulation prior。固定策略整段回放中，低压最优为 P04、高压最优为 P08、
静态折中为 P07；因此环境为动态策略保留了可学习收益。上板后必须用 Orin profile 重新检查
各项量级，不能把 simulation 系数直接当作真机最终系数。

Actor 输出30个节点-模型联合动作。除共享 joint scorer 外，另有一个
`global state -> 10 model residuals` 条件化 head，使 pressure 能独立改变每个模型的排序，
避免只改变softmax概率却始终保持同一个argmax。

训练CSV和TensorBoard分别保存accuracy、pressure/throughput、latency、energy、SLA五项，
Orin profile 后必须检查它们的均值量级，再冻结权重。

## 环境

```bash
source .venv-ppo/bin/activate   # PPO训练、恢复和推理
source .venv-mcmc/bin/activate  # MCMC baseline
```

重新生成五个catalog：

```bash
.venv-ppo/bin/python tools/build_scheduler_catalogs.py
```

以VGG19-SSD十档为例：

```bash
.venv-ppo/bin/python train.py \
  --mode sim \
  --device mps \
  --simulation-profile domain_randomized \
  --model-catalog-path configs/scheduler_catalogs/vgg19_ssd.json \
  --num-models 10 \
  --sla-latency-ms 150
```

低学习率恢复微调：

```bash
.venv-ppo/bin/python train.py \
  --mode sim \
  --no-cuda \
  --simulation-profile homogeneous \
  --model-catalog-path configs/scheduler_catalogs/vgg19_ssd.json \
  --resume checkpoints/final.pt \
  --learning-rate 0.00001
```

`--device auto` 的顺序为 CUDA → Apple MPS → CPU；显式请求不可用设备会直接报错，不会
静默回退。Codex沙箱内可能看不到Metal设备，需在允许访问GPU的本机进程运行。
共享GPU服务器默认用 `--cuda-memory-fraction 0.05` 限制单个PPO进程的CUDA显存上限；
正式启动前仍须用 `nvidia-smi` 确认视觉任务所在GPU，显存上限不能替代进程隔离。

Apple M5 smoke 中，当前小batch PPO 的 MPS 实测约122 simulation step/s，而 CPU 约
900 step/s；原因是网络较小且每步存在频繁的小张量与同步。正式训练仍支持并默认优先MPS，
但应通过增大rollout/minibatch后重新benchmark。3 seeds × 400k steps建议开GPU服务器并行，
服务器不是开始开发和smoke的前置条件。

## 坍缩门禁

每个候选 checkpoint 至少跑一次确定性 simulation inference，并对
`inference_steps.csv` 执行：

```bash
.venv-ppo/bin/python tools/check_policy_collapse.py inference_steps.csv
```

正式通过条件为：轨迹确定性使用至少5个模型、至少2个节点、低压/高压argmax不同、两组
模型概率总变差距离不低于0.05。早期smoke可显式使用
`--min-deterministic-models 2`，但不能把smoke通过写成正式通过。训练reward或平均utility
变好不能替代该门禁。
