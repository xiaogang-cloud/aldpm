# ALDPM 论文主实验大表设计

> 状态：表结构基线。所有数值均为待实验填充的占位符，不代表已有结果。  
> 对齐：大修总 spec、视觉模型选择 spec、结构化剪枝 spec。

## 1. 主表的唯一论点

在完全相同的候选模型仓库、设备画像、输入轨迹、SLA、预热/切换规则和随机种子下，ALDPM 的模型—节点联合决策，是否比固定规则、解耦策略和学习式对照取得更好的检测精度、尾延迟、可靠性与能耗折中。

主表不比较剪枝算法细节，不归因不同 backbone 的视觉能力，也不把 PPO 训练奖励当作系统主指标。

## 2. 推荐版式：一张跨双栏表，两个 Panel

推荐表题：

> **Overall scheduling performance and robustness under dynamic workloads.** Results are mean ± standard deviation over at least three seeds. All methods share identical candidate repositories, device profiles, workload traces, switching rules, and latency boundaries.

### Panel A：核心动态调度结果

固定 S3 全候选仓库、主异构 Jetson 集群和同一条混合动态轨迹。混合轨迹包含到达率阶跃、突发负载、带宽变化和节点下线。

| Group | Method | Model sel. | Node sel. | Dynamic | mAP@0.5:0.95 ↑ | E2E mean ↓ | E2E P95 ↓ | SLA viol. ↓ | Drop ↓ | Energy/frame ↓ | Peak mem. ↓ | Decision ↓ | Switch rate ↓ | Utility ↑ |
|---|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static | Random | ✓ | ✓ | ✗ | — | — | — | — | — | — | — | — | — | — |
| Static | Round-robin | fixed | ✓ | partial | — | — | — | — | — | — | — | — | — | — |
| Static | Highest-accuracy | fixed | ✓¹ | partial | — | — | — | — | — | — | — | — | — | — |
| Static | Lowest-latency | fixed | ✓¹ | partial | — | — | — | — | — | — | — | — | — | — |
| Heuristic | Min-queue | fixed | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — |
| Heuristic | Profile-greedy | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — |
| Decoupled | Node-only PPO | fixed | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — |
| Decoupled | Model-only PPO | ✓ | fixed | ✓ | — | — | — | — | — | — | — | — | — | — |
| Learning | Recent adaptive/RL baseline² | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Ablation | ALDPM w/o history | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — |
| Ablation | ALDPM w/o cross-node attention | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — |
| Ours | **ALDPM** | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — |

¹ 固定模型基线仍需统一节点规则，建议都使用 Min-queue。  
² 正式实验前必须锁定具体方法、代码版本和适配边界，终稿不能保留泛称。

### Panel B：候选仓库泛化与动作空间偏置检查

Panel B 每个仓库只报告一对核心结果：在线实际 `mAP@0.5:0.95 / SLA violation rate`，并给出跨仓库平均名次。

| Method | S1 SimpleGrid mAP ↑ | S1 SLA ↓ | S2 YOLO26 mAP ↑ | S2 SLA ↓ | S3 Full mAP ↑ | S3 SLA ↓ | S4 Balanced mAP ↑ | S4 SLA ↓ | Avg. rank ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | — | — | — | — | — | — | — | — | — |
| Min-queue | — | — | — | — | — | — | — | — | — |
| Profile-greedy | — | — | — | — | — | — | — | — | — |
| Node-only PPO | — | — | — | — | — | — | — | — | — |
| Model-only PPO | — | — | — | — | — | — | — | — | — |
| Recent adaptive/RL baseline | — | — | — | — | — | — | — | — | — |
| **ALDPM** | — | — | — | — | — | — | — | — | — |

## 3. 指标口径

| Column | Definition | Unit / aggregation |
|---|---|---|
| mAP@0.5:0.95 | 在线实际检测结果经统一评估器聚合；不得复制 catalog 候选 mAP | `%`, mean ± std |
| E2E mean / P95 | 请求进入至结果返回，包含排队、传输、必要的切换和推理 | `ms` |
| SLA viol. | `latency > locked_SLA` 的已完成请求比例 | `%` |
| Drop | 超时丢弃、队列溢出或节点失败导致的未完成请求比例 | `%` |
| Energy/frame | 集群增量能耗除以完成帧数 | `mJ/frame` |
| Peak mem. | 运行期间所有节点中的最大设备/统一内存占用 | `MiB` |
| Decision | 策略前向与动作生成，不含远程执行 | `ms/decision` |
| Switch rate | 引起加载、预热或候选替换的动作占比 | `%` |
| Utility | 锁定的论文归一化效用，不等于训练 reward；正文必须给公式 | dimensionless |

正文应把 mAP、E2E P95 和 SLA violation 视为三项主指标。Energy、Memory、Decision、Switch 是开销证据。Utility 只用于单一排序，不得替代原始指标；若公式无法在实验前锁定，就删除该列。

## 4. 统计和标记

- 核心结果至少 3 个随机种子，优先 5 个，统一报告 `mean ± std`。
- 使用 paired trials：同一 seed 下所有方法复用相同到达、带宽、背景任务和节点故障轨迹。
- 粗体为最佳，下划线为第二佳，按未四舍五入值判断。
- 对三项主指标执行 ALDPM 与最强非 ALDPM 基线的配对检验，并报告 effect size。
- “—”只表示不适用；失败、OOM、不支持分别写 `Fail`、`OOM`、`N/S`。
- 延迟保留 1 位小数；mAP、SLA、Drop、Switch 保留 2 位小数。
- 不使用红绿底色作为唯一编码，保证灰度打印可读。

## 5. LaTeX 实现骨架

依赖 `booktabs,multirow,makecell,threeparttable,graphicx,amssymb`。使用跨双栏 `table*` 与 `\scriptsize`，不要缩至 `\tiny`。

```latex
\begin{table*}[t]
\centering
\caption{Overall scheduling performance and robustness under dynamic workloads.}
\label{tab:overall_scheduling}
\scriptsize
\setlength{\tabcolsep}{2.7pt}
\renewcommand{\arraystretch}{1.08}
\begin{threeparttable}
\textbf{Panel A: Main results on the full heterogeneous repository (S3).}\\[-2pt]
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccc r r r r r r r r r r}
\toprule
& & \multicolumn{3}{c}{Decision capability} & Accuracy
& \multicolumn{2}{c}{Latency (ms)} & \multicolumn{2}{c}{Reliability (\%)}
& \multicolumn{2}{c}{Resource} & \multicolumn{2}{c}{Overhead} & Overall \\
\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-8}
\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(lr){13-14}\cmidrule(lr){15-15}
Group & Method & Model & Node & Dyn. & mAP $\uparrow$
& Mean $\downarrow$ & P95 $\downarrow$ & SLA $\downarrow$ & Drop $\downarrow$
& mJ/fr. $\downarrow$ & MiB $\downarrow$ & Dec. ms $\downarrow$
& Switch $\downarrow$ & Utility $\uparrow$ \\
\midrule
Static & Random & \checkmark & \checkmark & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Static & Round-robin & fixed & \checkmark & partial & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Static & Highest-accuracy & fixed & \checkmark & partial & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Static & Lowest-latency & fixed & \checkmark & partial & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
\addlinespace
Heuristic & Min-queue & fixed & \checkmark & \checkmark & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Heuristic & Profile-greedy & \checkmark & \checkmark & \checkmark & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Decoupled & Node-only PPO & fixed & \checkmark & \checkmark & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Decoupled & Model-only PPO & \checkmark & fixed & \checkmark & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Learning & Recent adaptive/RL & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
\addlinespace
Ablation & ALDPM w/o history & \checkmark & \checkmark & \checkmark & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Ablation & ALDPM w/o attention & \checkmark & \checkmark & \checkmark & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
\midrule
Ours & \textbf{ALDPM} & \checkmark & \checkmark & \checkmark & -- & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
\bottomrule
\end{tabular}}

\vspace{3pt}
\textbf{Panel B: Robustness across candidate repositories.}\\[-2pt]
\resizebox{\textwidth}{!}{%
\begin{tabular}{l rr rr rr rr r}
\toprule
& \multicolumn{2}{c}{S1: SimpleGrid} & \multicolumn{2}{c}{S2: YOLO26}
& \multicolumn{2}{c}{S3: Full} & \multicolumn{2}{c}{S4: Balanced} & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Method & mAP $\uparrow$ & SLA $\downarrow$ & mAP $\uparrow$ & SLA $\downarrow$
& mAP $\uparrow$ & SLA $\downarrow$ & mAP $\uparrow$ & SLA $\downarrow$ & Rank $\downarrow$ \\
\midrule
Random & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Min-queue & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Profile-greedy & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Node-only PPO & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Model-only PPO & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
Recent adaptive/RL & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
\midrule
\textbf{ALDPM} & -- & -- & -- & -- & -- & -- & -- & -- & -- \\
\bottomrule
\end{tabular}}
\end{threeparttable}
\end{table*}
```

## 6. 与其他表的边界

主表之外保留三张目的单一的小表：

1. **Candidate portfolio**：候选 ID、backbone/head、precision、compression、mAP、FLOPs，以及各 Jetson 的 P50/P95、memory、energy，证明动作空间真实且有差异。
2. **Pruning comparison**：B0--B4/M0/M1 在相同 FLOPs 预算下的精度、参数、Jetson 延迟和能耗，证明离线候选构建质量。
3. **Full ablation**：统一压缩强度、无 attention、无 history、无 pressure、node-only、model-only，完成因果分析。

## 7. 填表前阻塞项

- 锁定一个可运行且公平的近期 adaptive/RL baseline。
- 锁定主异构 Jetson 集群型号、数量和功耗模式。
- 锁定 SLA、混合动态轨迹和持续时间。
- 固定 `Profile-greedy` 的唯一评分公式，且不使用 test 调参。
- 修复真实环境候选画像接入，确保候选特征实际进入策略。
- 统一在线实际 mAP 的计算，禁止用 catalog mAP 替代检测输出。
- 从统一结果长表自动生成 LaTeX，禁止人工复制主结果。
