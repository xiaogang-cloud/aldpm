# ALDPM

Reinforcement learning-based model deployment scheduler for edge computing nodes (NVIDIA Jetson). The agent learns to dispatch AI models across heterogeneous edge devices to maximize inference utility while minimizing resource cost and latency violations.

## Visual Model Library

The five trained detector baselines now live together on `master` in [model_library/](model_library/README.md): V1 VGG-19 SSD, V2 ResNet-50 SSD, V3 YOLO26m Native, V4 MobileNetV4 + YOLO26, and V5 EfficientNetV2-S + YOLO26. Each directory contains model code, inference/validation/training entry points, original training logs, canonical metrics and an **original, unpruned/unquantized checkpoint** manifest. A weight file appears only after download and SHA-256 verification; missing downloads are not presented as complete.

[Training documentation / 训练文档](docs/training/README.md) · [Experiment records / 实验记录](docs/training/experiment_records.md) · [Setup & reproduction](docs/training/reproduce.md)

```bash
python model_library/tools/sync_model_library.py --check-only
python model_library/v2_resnet50_ssd/infer.py --help
```

The root `train.py` / `infer.py` commands below are for the **PPO scheduler**, not the vision detectors. Historical visual experiments are preserved in `model_library/legacy/` and in pre-cleanup commit `5cecdc2`.

## Overview

![System Architecture](docs/architecture.png)

Given a set of edge nodes and a model catalog, the RL agent observes per-node resource states (GPU/memory/bandwidth/queue length) and decides **which model** to dispatch to **which node** at each step. The policy is trained with PPO to jointly optimize:

- **Utility** — inference quality weighted by model mAP scores
- **Cost** — resource consumption penalty
- **Violation** — latency SLA breach penalty

## Project Structure

```
aldpm/
├── train.py              # PPO training entry (simulation / real mode)
├── infer.py              # Policy evaluation with trained checkpoints
├── deploy.py             # Real deployment on Jetson nodes via SSH
├── app.py                # Interactive simulation dashboard
├── val.py                # Validation & rollout visualization
├── model_library/       # V1–V5 original detectors, scripts, weights and records
├── docs/training/       # Training guide and canonical experiment results
├── model_library/legacy/ # Historical visual code/configs (not active entry points)
├── models/
│   ├── policy.py         # Actor-Critic networks
│   └── state_encoder.py  # Node & model state encoder
├── deploy/
│   ├── ssh_client.py     # SSH connection pool for edge nodes
│   ├── node_manager.py   # Node health check & model deployment
│   └── real_env.py       # Real-world environment adapter
├── utils/
│   ├── checkpoint.py     # Model save/load utilities
│   ├── normalizer.py     # Running mean-std normalizer
│   └── tensor_utils.py   # State tensor construction
└── tuner_example.py      # Hyperparameter tuning with Optuna
```

## Training

```bash
# Simulation training (default)
python train.py

# Real edge-node online training
python train.py --mode real --nodes-config nodes_template.json

# Resume from checkpoint
python train.py --resume checkpoints/step_100000.pt
```

## Evaluation

```bash
python infer.py --checkpoint checkpoints/final.pt --episodes 10
```

## Deployment

```bash
# Deploy trained policy to physical Jetson cluster
python deploy.py --checkpoint checkpoints/final.pt --nodes-config nodes_template.json
```

## Requirements

```
torch>=2.5
numpy>=2.4
tyro>=1.0
wandb>=0.26
optuna>=4.8
```

See `requirements.txt` for the full list.
