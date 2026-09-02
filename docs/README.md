# 文档导航

- [训练与五模型结果](training/README.md)：先读这里。
- [详细实验记录表](training/experiment_records.md)：实际硬件、参数、COCO结果与曲线解释。
- [模型运行与复现](training/reproduce.md)：依赖、推理、val与重跑入口。
- [目录整理/回退](training/repository_layout.md)：备份提交、历史归档、权重下载边界。
- [模型库](../model_library/README.md)：五套代码和各自原权重说明。
- [MCMC baseline](baselines/mcmc/README.md)：单板压缩方法、统一在线评价指标与上板运行手册。
- [RL与MCMC六天执行计划](experiments/rl_mcmc_six_day_plan.md)：无板准备、simulation预训练、真机标定与正式测量。
- [PPO Apple MPS预训练smoke](experiments/ppo_mps_pretrain_smoke_2026-09-01.md)：设备、配置、指标与未收敛结论。
- [PPO服务器预训练与坍缩诊断](experiments/ppo_server_pretrain_2026-09-01.md)：reward校准、条件化Actor、分段门禁和候选权重。
- [MIO-TCD 二分类检测实验](experiments/miotcd_binary_20260901/README.md)：五模型第二数据集训练、统一验证与归档。
- [UA-DETRAC 剪枝实验数据](实验数据-DETRAC.md)：原有五模型50档剪枝权重与完整验证数据。
- [MIO-TCD 实验数据](实验数据-MIO-TCD.md)：第二数据集五模型训练状态与正式固定验证结果。
- `spec/`：设计规格，包含SSD实现、模型选择、实验表及剪枝方案；设计值不等于已完成测量。
- `JSA-D-26-01247-major-revision-spec.md`：论文修订设计。
