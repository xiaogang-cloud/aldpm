from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.simulation_env import SimulationConfig, SimulationEnv
from models.policy import Actor, Critic
from models.state_encoder import StateEncoder, StateEncoderConfig
from train import catalog_model_oracle_scores
from utils.normalizer import RunningNormalizer
from utils.tensor_utils import build_state_tensor


def controlled_state(base: dict[str, np.ndarray], pressure: float, best_node: int) -> dict[str, np.ndarray]:
    state = {key: np.asarray(value).copy() for key, value in base.items()}
    nodes = state["gpu_usage"].shape[0]
    gpu = np.full((nodes, 1), 0.85, dtype=np.float32)
    memory = np.full((nodes, 1), 0.75, dtype=np.float32)
    bandwidth = np.full((nodes, 1), 0.30, dtype=np.float32)
    queue = np.full((nodes, 1), 0.80, dtype=np.float32)
    gpu[best_node] = 0.05
    memory[best_node] = 0.10
    bandwidth[best_node] = 1.00
    queue[best_node] = 0.00
    state.update(
        gpu_usage=gpu,
        memory_usage=memory,
        bandwidth=bandwidth,
        queue_length=queue,
        load_history=np.repeat(gpu, state["load_history"].shape[1], axis=1),
        pressure=np.full((nodes, 1), pressure, dtype=np.float32),
        performance_matrix=np.zeros_like(state["performance_matrix"]),
    )
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pressure-points", type=int, default=101)
    parser.add_argument("--min-models", type=int, default=5)
    parser.add_argument("--min-node-accuracy", type=float, default=0.8)
    parser.add_argument("--min-tv-distance", type=float, default=0.05)
    args = parser.parse_args()

    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint.get("args", {})
    num_nodes = int(config.get("num_nodes", 3))
    num_models = int(config.get("num_models", 10))
    history_length = int(config.get("history_length", 8))
    obs_dim = int(config.get("obs_dim", 128))
    catalog = str(args.catalog or config.get("model_catalog_path") or "model_catalog.json")
    sla_ms = float(config.get("sla_latency_ms", 200.0))

    encoder = StateEncoder(StateEncoderConfig(
        num_nodes=num_nodes,
        history_length=history_length,
        hidden_dim=128,
        embed_dim=obs_dim,
        num_models=num_models,
        model_feature_dim=int(config.get("model_feature_dim", 2)),
    )).to(device)
    actor = Actor(obs_dim, num_nodes, num_models).to(device)
    critic = Critic(obs_dim).to(device)
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    actor.load_state_dict(checkpoint["actor_state_dict"])
    critic.load_state_dict(checkpoint["critic_state_dict"])
    encoder.eval()
    actor.eval()

    normalizer = RunningNormalizer()
    normalizer.load_state_dict(checkpoint["normalizer"])
    env = SimulationEnv(SimulationConfig(
        num_nodes=num_nodes,
        num_models=num_models,
        history_length=history_length,
        model_catalog_path=catalog,
        sla_latency_ms=sla_ms,
        seed=12345,
    ))
    base = env.get_state()
    pressures = np.linspace(0.0, 1.0, args.pressure_points)
    rows: list[dict[str, object]] = []
    with torch.no_grad():
        for best_node in range(num_nodes):
            for pressure in pressures:
                raw = controlled_state(base, float(pressure), best_node)
                tensor = build_state_tensor(normalizer.normalize(raw), device)
                node_emb, model_emb, global_emb = encoder(tensor)
                logits = actor(node_emb, model_emb, global_emb)
                node_probs, model_probs = actor.marginal_probabilities(logits)
                action = logits.argmax(dim=-1)
                node, model = actor.decode_action(action)
                oracle = int(catalog_model_oracle_scores(tensor).argmax(dim=-1).item())
                rows.append({
                    "pressure": float(pressure),
                    "best_node": best_node,
                    "node": int(node.item()),
                    "model": int(model.item()),
                    "oracle_model": oracle,
                    "node_probs": node_probs[0].cpu().tolist(),
                    "model_probs": model_probs[0].cpu().tolist(),
                })

    node_accuracy = float(np.mean([row["node"] == row["best_node"] for row in rows]))
    model_counts = Counter(int(row["model"]) for row in rows)
    node_counts = Counter(int(row["node"]) for row in rows)
    oracle_accuracy = float(np.mean([row["model"] == row["oracle_model"] for row in rows]))
    low = np.mean([row["model_probs"] for row in rows if row["pressure"] <= 0.2], axis=0)
    high = np.mean([row["model_probs"] for row in rows if row["pressure"] >= 0.8], axis=0)
    tv_distance = float(0.5 * np.abs(low - high).sum())
    passed = (
        len(model_counts) >= args.min_models
        and len(node_counts) >= min(2, num_nodes)
        and node_accuracy >= args.min_node_accuracy
        and tv_distance >= args.min_tv_distance
    )
    print(json.dumps({
        "passed": passed,
        "checkpoint": str(args.checkpoint),
        "catalog": catalog,
        "sla_ms": sla_ms,
        "deterministic_model_counts": dict(sorted(model_counts.items())),
        "deterministic_node_counts": dict(sorted(node_counts.items())),
        "node_counterfactual_accuracy": node_accuracy,
        "model_oracle_accuracy_diagnostic": oracle_accuracy,
        "low_high_tv_distance": tv_distance,
    }, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
