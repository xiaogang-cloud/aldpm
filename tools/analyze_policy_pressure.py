"""Inspect whether a trained policy changes its model ranking with pressure."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.simulation_env import SimulationConfig, SimulationEnv
from models.policy import Actor
from models.state_encoder import StateEncoder, StateEncoderConfig
from utils.normalizer import RunningNormalizer
from utils.tensor_utils import build_state_tensor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved = checkpoint["args"]
    num_nodes = int(saved["num_nodes"])
    num_models = int(saved["num_models"])
    history_length = int(saved["history_length"])
    obs_dim = int(saved["obs_dim"])

    encoder = StateEncoder(StateEncoderConfig(
        num_nodes=num_nodes,
        history_length=history_length,
        hidden_dim=128,
        embed_dim=obs_dim,
        num_models=num_models,
        model_feature_dim=int(saved["model_feature_dim"]),
    )).to(device)
    actor = Actor(obs_dim, num_nodes, num_models).to(device)
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    actor.load_state_dict(checkpoint["actor_state_dict"])
    encoder.eval()
    actor.eval()

    normalizer = RunningNormalizer()
    normalizer.load_state_dict(checkpoint["normalizer"])
    config = SimulationConfig(
        num_nodes=num_nodes,
        num_models=num_models,
        history_length=history_length,
        model_catalog_path=args.catalog,
        sla_latency_ms=float(saved["sla_latency_ms"]),
        seed=123,
    )
    raw_reference = SimulationEnv(config).reset()

    print("pressure normalized argmax_node argmax_model top_model_prob model_probs")
    for pressure in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95):
        raw = copy.deepcopy(raw_reference)
        raw["pressure"][:] = pressure
        state = normalizer.normalize(raw)
        with torch.no_grad():
            node_emb, model_emb, global_emb = encoder(build_state_tensor(state, device))
            logits = actor(node_emb, model_emb, global_emb)
            node_probs, model_probs = actor.marginal_probabilities(logits)
            action = int(torch.argmax(logits, dim=-1).item())
        model_prob_values = model_probs[0].cpu().numpy()
        print(
            f"{pressure:.2f} {float(state['pressure'][0, 0]):+.4f} "
            f"{action // num_models} {action % num_models} "
            f"{float(model_prob_values.max()):.6f} "
            + np.array2string(model_prob_values, precision=4, suppress_small=True)
        )

    print("\none_step_reward_oracle (same seed/node, one action)")
    for pressure in (0.1, 0.5, 0.9):
        rewards = []
        for model_id in range(num_models):
            env = SimulationEnv(config)
            env.reset()
            env._backlog_frames = (
                env._processing_rate_fps * config.pressure_window_seconds * pressure
            )
            env.current_pressure = pressure
            env.dispatch(0, model_id)
            _, reward, _, info = env.tick()
            rewards.append((reward, model_id, float(info["pressure"])))
        print(f"pressure={pressure:.2f} ranking={sorted(rewards, reverse=True)[:5]}")


if __name__ == "__main__":
    main()
