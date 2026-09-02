# MCMC 方法与实现

## 作为 baseline 的定位

MCMC 参考 *Multi-Constrained Model Compression via One-Stage Envelope Reinforcement
Learning*，用于在单块目标板上搜索一个固定压缩模型。它与本文强化学习调度方法的
区别是：MCMC 在部署前离线选择压缩策略，测试时始终运行选定的固定模型；本文方法
在在线阶段根据系统状态选择节点和模型。

MCMC baseline 不交给 ALDPM 调度，也不添加动态模型切换能力。两者只共用评价器。

## 搜索过程

1. Actor 按可剪层依次输出连续剪枝率。
2. 动作经过最小通道数和 8 通道对齐，变成可执行的保留通道数。
3. 探针对模型执行依赖安全的物理剪枝、固定预算恢复训练、完整验证和单板测量。
4. 每个 episode 完成所有层后，返回终局多目标结果：准确率、FLOPs、平均推理延迟和
   峰值显存。
5. Critic 使用多偏好 convex-envelope target；满足硬约束的候选优先，再按锁定偏好
   选择策略。
6. 每个真实候选必须对应一个可加载的物理 checkpoint；最终保存
   `best_strategy.json` 和 `best_model.pt`。

## 代码对应关系

| 文件 | 作用 |
|---|---|
| `MCMC/agent.py` | one-stage envelope MO-DDPG |
| `MCMC/search_space.py` | 逐层状态、动作量化和可剪层定义 |
| `MCMC/probe.py` | 真实探针命令协议与 synthetic smoke 探针 |
| `MCMC/search.py` | 搜索、约束筛选、记录和 checkpoint 管理 |
| `MCMC/run_search.py` | 搜索入口 |
| `MCMC/benchmark_checkpoint.py` | 固定 checkpoint 的前向 smoke benchmark |
| `MCMC/evaluate_events.py` | 正式请求轨迹评价入口 |
| `utils/system_metrics.py` | MCMC 与 RL 共用的请求级指标实现 |

## 真实压缩探针协议

配置中的 `probe.command` 会收到：

```text
--request-json /path/request.json --result-json /path/result.json
```

请求包含每层的 `prune_ratio`、`removed_channels` 和 `kept_channels`。探针需要原子写出：

```json
{
  "map_50_95": 0.41,
  "latency_ms": 52.7,
  "flops_g": 48.2,
  "peak_memory_mib": 986.0,
  "checkpoint_path": "/absolute/path/to/episode_candidate.pt"
}
```

不能只修改 mask 或配置而不生成物理 checkpoint。检测头、残差输出、concat/split 和
attention 接口必须遵循依赖图，不能按模块名称直接剪除。

## 公平比较原则

- MCMC 与 RL 使用同一数据轨迹、目标板、功耗模式、精度、batch、输入尺寸和 SLA。
- 两边采用相同 score threshold、ignored-region 规则和 COCOeval 参数。
- MCMC 可以保持朴素、串行和低效，但不能故意欠训练、缩短验证集或伪造较差结果。
- 模型库已有 P00–P09 可用于启动验收，但不能冒充重新搜索得到的 MCMC 策略。
