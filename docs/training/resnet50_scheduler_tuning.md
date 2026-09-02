# ResNet-50 SSD 调度策略仿真调参记录

## 实验摘要

本实验在 2026-09-01 完成，目标是在没有 Jetson Orin Nano 真机的阶段，为
`resnet50_ssd` 十档模型库预训练一个不会坍缩的 PPO 调度器。实验不是在比较视觉模型的
训练精度，而是在固定视觉模型库后学习“当前系统状态下把请求发给哪个节点、使用哪个压缩
模型”。最终选择 `r4 / seed1`：其确定性策略在 5,000 个 domain-randomized 调度步中实际
覆盖 P03/P04/P05/P08/P09 和全部三个节点，满足事先锁定的“模型数 ≥5、节点数 ≥2”门禁。

本页记录的是一次完整的仿真预训练与超参数选择过程。根据最终交付策略，本地只保留通过门禁
且实际被选中的 `r4 / seed1` 权重；r0–r3b 和 seed2 都是诊断轮次，其 checkpoint 不进入
本地交付，避免部署时误选。各轮超参数、门禁现象和淘汰原因由下表长期保留。

## 实验环境与可复现边界

- 训练主机：共享 CUDA 服务器；PPO 单进程运行，显存比例上限为 0.05。
- 服务器同期存在视觉训练任务，所以不同轮次的 SPS 不可作为算法效率对比。共享计算只改变
  墙钟时间，不改变 step 数、随机种子、catalog、reward 或门禁结论。
- 正式训练 profile：`domain_randomized`；每个 episode 随机化节点速度、带宽、背景负载、
  板级功耗、冷启动与到达压力，并用五个 pressure bin 平衡低压至高压初态。
- 软件入口：`train.py`、`infer.py`；环境定义：`env/simulation_env.py`。
- 模型目录 SHA256：`e7306944bb90dedb85855af336a442ccda6d83ece6eadb496e2bfa0287c5439f`。
- 仿真没有真实图像推理、detections 和 GT，因此 COCO AP/AR 必须保持 `N/A`。catalog 中的
  AP50:95 是已完成的整套 UA-DETRAC validation 结果，只作为模型候选特征和 reward utility。

## 固定任务定义

- 模型组：`resnet50_ssd`，P0–P9 共 10 个物理模型。
- 模型精度：模型库整套 UA-DETRAC validation 的 COCO `AP50_95`。
- 仿真延迟：上板前使用 `simulation_latency_ms`；Orin profile 后必须替换，不能作为正式结果。
- 动作：3 个节点 × 10 个模型，共 30 个联合离散动作。
- 仿真 SLA：200 ms。100 ms 扫描时十个静态模型的违反率为 99.3%–100%，没有可学习的约束梯度；200 ms 时约为 1%–20%。真机 SLA 需在 profile 后重新锁定。
- 正式门禁：确定性模型数 ≥5、节点数 ≥2、低/高压模型分布 TV ≥0.05；另外要求节点反事实准确率 ≥0.8。
- 解析 reward oracle：在固定目录和当前 reward 下，pressure 从 0 到 1 的最优模型依次覆盖 P3/P4/P5/P8/P9，故本组“至少 5 个模型”有理论依据。

## 模型与训练链路

每个节点输入 GPU、内存、带宽、队列、8 步负载历史、pressure 和近期性能矩阵，经节点 MLP、四头节点注意力与残差连接得到 3×128 节点表示。十个候选模型以 `(AP50_95, latency/SLA)` 编码为 10×128 模型表示。Actor 对全部节点—模型组合打分并输出 30 个 logits；额外的 pressure 条件模型 head 只改变模型排序，不改变动作空间。Critic 从全局节点池化表示预测标量状态价值。

PPO 使用 clipped surrogate、GAE 和联合动作 log-prob。防坍缩辅助项都由显式系数控制；纯 PPO 默认全部为 0。模型 oracle 仅在系数大于 0 时计算，目标来自与当前 reward 同方向的目录解析最优模型，并对五个 pressure 最优区做类别平衡。

逐请求仿真 reward 为：

```text
4.0 × AP50:95 × (1 - pressure)
+ 2.0 × pressure × (1 - min(inference_latency / SLA, 1))
- 0.2 × min(E2E / SLA, 3)
- 0.15 × min(Energy/frame / energy_reference, 3)
- 0.5 × I(E2E > SLA)
```

这里的 oracle auxiliary 不是替代 PPO，也不直接指定 30 维联合动作。它只用 catalog 的精度、
延迟代理和 pressure 构造当前模型方向的监督信号；节点仍由 PPO 根据 GPU、队列、带宽等状态
学习。最终 loss 是 PPO policy loss、value loss、entropy 项和系数为 1.0 的模型 oracle
cross-entropy 之和。节点反事实准确率 1.0 说明节点选择确实响应节点状态，而不是永远固定到
同一块板。

pressure 的定义为当前积压帧数除以近期处理容量：

```text
pressure = backlog_frames / (EMA_processing_fps × pressure_window_seconds)
```

处理容量来自近期已完成请求吞吐量的 EMA，而不是剩余视频帧或 `tick_delay`。慢请求会延长
仿真时间、累积更多到达帧并降低近期处理能力，因此高压状态不是单独随机塞给网络的标签，
而会继续随调度结果演化。

## 已完成轮次

| 轮次 | 起点 | 关键超参数 | steps | 模型门禁 | 节点反事实 | TV | 结论 |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| r0 | 随机初始化 | oracle=0, entropy=0.02 | 50,176 | P9（1 个） | 1.000 | 0.083 | 纯 PPO 能感知 pressure，但确定性模型坍缩 |
| r1 | 随机初始化 | oracle=0.02, entropy=0.02 | 25,600 | P8/P9（2 个） | 1.000 | 0.102 | 方向有效，辅助过弱 |
| r2 | 随机初始化 | oracle=0.10, entropy=0.01 | 25,600 | P9（1 个） | 1.000 | 0.120 | 概率条件化增强，但尚未跨过 argmax |
| r3b | 随机初始化 | oracle=0.50, entropy=0.01 | 25,600 | P3/P8（2 个） | 1.000 | 0.256 | 对齐率提升，但仍未过五模型门禁 |
| r4 / seed1 | 随机初始化 | oracle=1.00, entropy=0 | 25,600 | P3/P4/P5/P8/P9（5 个） | 1.000 | 0.205 | **正式候选；5×1000 轨迹门禁通过** |
| r5 / seed2 | 随机初始化 | oracle=1.00, entropy=0 | 25,600 | P3/P4/P5/P9（4 个） | 未复测 | 0.334 | 25k 未过，继续同配置训练 |
| r5 / seed2 | 从本 seed 的 25k 续训 | oracle=1.00, entropy=0 | 50,176 | P3/P4/P5/P8/P9（5 个） | 未复测 | 0.895 | 原门禁通过，但中间三模型占比很低，仅作鲁棒性诊断 |

除显式标注的 seed2 外，轮次固定 seed=1、rollout=512、minibatches=4、update epochs=4、学习率 `3e-4`、`gamma=0.99`、`GAE lambda=0.95`、clip=0.2、vf=0.5、最大梯度范数=0.5。每个新超参数轮次都从随机初始化开始；seed2 的 50k 是同一 seed2 训练的自然续跑。

调参结论可以分成三步理解：

1. r0 证明单纯增加 entropy 不能解决确定性 argmax 坍缩；策略概率会随 pressure 变化，但
   最终动作仍全部落在 P09。
2. r1–r3b 逐渐增加与 reward 同方向的 oracle 强度。TV 和模型覆盖总体增加，说明网络已经
   学会状态条件化，但较弱系数不足以让五个理论最优区都跨过 argmax。
3. r4 将 oracle 提到 1.0 并把 entropy 降为 0，seed1 在 25,600 steps 达标。相同配置的
   seed2 在 25,600 steps 仅覆盖四个模型；续训至 50,176 steps 虽形式达标，但 P04/P05/P08
   仅出现 3/2/15 次，鲁棒性明显弱于 seed1，因此只作为诊断权重保留。

这意味着当前权重解决的是“预训练策略明显坍缩”的工程门禁，并不代表该超参数已经通过多
随机种子统计显著性验证。正式论文实验仍应在真机 profile 后至少复跑三个 seed，并同时报告
均值、标准差和失败 seed。

## 最终仿真权重

最终选择 r4/seed1，而不是仅形式上通过的 seed2/50k。seed1 的五个模型在 5,000 步中分别出现 67/119/679/637/3,498 次，三节点分别出现 867/1,465/2,668 次；不存在只出现一两次来凑门禁的情况。整段轨迹统一汇总：E2E P95 `173.370 ms`、SLA `200 ms`、违反率 `1.28%`、仿真 Energy/frame `173.307475 mJ`。仿真不产生真实 detection，COCO AP/AR 保持 `N/A`。

- 权重：`pths/ALDPM_v4seed1/ALDPM_v4seed1.pt`
- 权重 SHA256：`e8686bd7601ba9d570ff1d21ba130cfa2f7c1f6bfdc612875bd5bc3d122d3c34`
- 完整超参数：`artifacts/scheduler/resnet50_ssd/config.json`
- 门禁结果：`artifacts/scheduler/resnet50_ssd/gate_result.json`
- 机器可读清单：`artifacts/scheduler/resnet50_ssd/manifest.json`

最终选择的完整超参数如下：

| 类别 | 参数 | 值 |
| --- | --- | ---: |
| 运行 | seed / total steps | 1 / 25,600 |
| 采样 | rollout / minibatches / epochs | 512 / 4 / 4 |
| PPO | learning rate / gamma / GAE lambda | 3e-4 / 0.99 / 0.95 |
| PPO | clip / value coefficient / max grad norm | 0.2 / 0.5 / 0.5 |
| 防坍缩 | oracle / entropy / model diversity / node diversity | 1.0 / 0 / 0 / 0 |
| 系统 | nodes / models / joint actions | 3 / 10 / 30 |
| 仿真 | profile / episode steps / history | domain-randomized / 400 / 8 |
| 指标 | SLA / energy reference | 200 ms / 100 mJ/frame |
| 资源 | CUDA memory fraction | 0.05 |

`config.json` 是超参数的机器可读真值；表格只摘录影响结论的字段。

## 门禁与指标结果

门禁使用冻结 checkpoint normalizer 的确定性推理，跑 5 episodes × 1,000 steps。不能用
采样动作的偶然覆盖替代确定性门禁，也不能在评测过程中继续更新 normalizer。

| 检查项 | 结果 | 判定 |
| --- | --- | --- |
| 确定性模型覆盖 | P03/P04/P05/P08/P09；67/119/679/637/3,498 次 | 5 个，通过 |
| 确定性节点覆盖 | node0/node1/node2；867/1,465/2,668 次 | 3 个，通过 |
| 低压主选 | P05 | 与高压不同 |
| 高压主选 | P09 | 与低压不同 |
| 低/高压模型分布 TV | 0.204583 | ≥0.05，通过 |
| 节点反事实准确率 | 1.000 | ≥0.8，通过 |
| E2E P95 | 173.370 ms | 仿真代理 |
| SLA 违反率 | 1.28%，SLA=200 ms | 仿真代理 |
| Energy/frame | 173.307475 mJ | 仿真代理 |
| 在线 COCO AP/AR | N/A | 真机统一 COCOeval 后产生 |

E2E P95、SLA 违反率和 Energy/frame 都由 5,000 个请求的原始 accumulator 合并后统一计算，
不是先求每个 episode 指标再平均。真机在线 COCO 也应把整段轨迹的 GT 和 detections 聚合后
只执行一次 COCOeval，输出 AP、AP50、AP75、APs/APm/APl 和 AR1/AR10/AR100 等完整指标。

## 本地归档结构

```text
pths/
└── ALDPM_v4seed1/
    ├── ALDPM_v4seed1.pt                # 唯一保留的部署候选权重
    └── README.md                       # 权重来源、哈希和配套文件索引

artifacts/scheduler/resnet50_ssd/
├── config.json                         # 最终 seed1 配置
├── gate_result.json                    # 最终门禁机器可读结果
├── model_catalog.json                  # 冻结的十模型目录
├── manifest.json                       # 最终交付清单，checkpoint 为仓库相对路径
└── local_recheck/                      # 下载后在本机重跑的 5×1000 轨迹
```

最终权重 SHA256 为
`e8686bd7601ba9d570ff1d21ba130cfa2f7c1f6bfdc612875bd5bc3d122d3c34`，同时写入
`manifest.json`。r0、r1、r2、r3b 和 seed2 的本地 checkpoint 已主动删除，只保留本文中的
实验记录；r3 因启动后中断，本来就没有可交付 checkpoint。

## 复现最终门禁

在仓库根目录执行：

```bash
.venv-ppo/bin/python infer.py \
  --checkpoint pths/ALDPM_v4seed1/ALDPM_v4seed1.pt \
  --mode env \
  --device cpu \
  --seed 1 \
  --episodes 5 \
  --max-steps 1000 \
  --num-nodes 3 \
  --num-models 10 \
  --simulation-profile domain_randomized \
  --sla-ms 200 \
  --model-catalog artifacts/scheduler/resnet50_ssd/model_catalog.json \
  --output-dir artifacts/scheduler/resnet50_ssd/recheck

.venv-ppo/bin/python tools/check_policy_collapse.py \
  artifacts/scheduler/resnet50_ssd/recheck/inference_steps.csv
```

训练命令较长，完整参数以 `config.json` 为准。若重跑训练，必须使用新的输出目录并从随机
初始化开始；不要覆盖已经归档的 r4 权重，也不要把 seed2/50k 当成 seed1 的续训结果。

这只是 ResNet-50 SSD 组的仿真预训练权重。上 Orin 后必须先回填十个模型的真实 latency/energy，重新锁定 SLA 和 energy reference，再做短程微调和同一门禁；不能把这里的仿真 E2E/能耗填写进正式论文表格。

## 评测约束

推理时冻结 checkpoint 的 running-normalizer，不允许评测轨迹继续更新统计。跨 episode 汇总必须合并所有原始请求后统一计算 E2E P95、SLA 违反率和总能耗/总完成帧；COCO GT/detections 也只在整段轨迹末执行一次 COCOeval，不能平均 episode 或 batch 指标。

## 上板后的下一步

1. 对每块 Orin Nano、每个 P00–P09 分别 profile 预热后延迟、冷启动、板级增量能耗和内存，
   写回真实 catalog；不要直接沿用仿真 latency/energy。
2. 用业务约束重新锁定 SLA，并检查 accuracy、pressure、latency、energy、violation 五项
   reward 的均值量级，防止最低精度模型再次占据全部动作。
3. 以本权重作为初始化做短程真机微调；保存微调前后两个 checkpoint，禁止原地覆盖。
4. 在完整测试轨迹上同时保存每个请求的 dispatch/return 时间、完成帧数、tegrastats 能耗、
   GT 和 detection，最后统一产生 E2E P95、SLA 违反率、Energy/frame 和完整 COCO AP/AR。
5. 对 PPO、静态策略和 MCMC baseline 使用同一输入轨迹、SLA、模型库、预热规则和 evaluator，
   否则指标不能横向比较。
