# ALDPM

Reinforcement learning-based model deployment scheduler for edge computing nodes (NVIDIA Jetson). The agent learns to dispatch AI models across heterogeneous edge devices to maximize inference utility while minimizing resource cost and latency violations.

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
├── vgg-19/              # Migrated visual-model source tree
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
