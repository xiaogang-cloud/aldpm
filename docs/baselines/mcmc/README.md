# MCMC baseline 文档

本目录归档 MCMC 单板模型压缩 baseline 的方法边界、统一在线评价协议和上板运行流程。

- [方法与实现](method.md)：MCMC 做什么、如何搜索压缩策略、与强化学习调度的关系。
- [统一评价指标](evaluation.md)：E2E、完整 COCO AP/AR、SLA 和 Energy/frame 的定义与输出。
- [单板运行手册](runbook.md)：smoke test、真实搜索、上板采集、正式聚合和验收清单。

代码位于仓库根目录 `MCMC/`。MCMC 只搜索并运行固定压缩模型，不接入 ALDPM
调度；正式评价阶段与 RL 调度共用 `utils/system_metrics.py`，保证比较口径一致。

## 当前状态

- one-stage envelope MO-DDPG 搜索框架：已实现。
- 真实压缩探针协议：已实现，具体物理剪枝/恢复训练由探针命令执行。
- 当前已有最好物理压缩模型的 CPU smoke：已完成，只作加载和前向验收。
- 请求级统一 evaluator：已实现。
- 完整 COCO 12 项 AP/AR：已实现。
- Jetson `tegrastats` 功耗采集：已接入。
- 目标板正式 MCMC 搜索与 full trajectory 测量：待连接目标板后执行。

任何带 `synthetic: true` 的结果或 CPU forward-only 结果都不能写入正式对比表。
