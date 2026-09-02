import argparse
import os
from dataclasses import dataclass

import numpy as np
import torch

from models.policy import Actor, Critic
from env.simulation_env import SimulationConfig, SimulationEnv
from utils.device import resolve_torch_device
from models.state_encoder import StateEncoder, StateEncoderConfig
from utils.tensor_utils import build_state_tensor
from utils.checkpoint import load_checkpoint


def format_state(state):
    lines = []
    gpu = state["gpu_usage"].reshape(-1)
    mem = state["memory_usage"].reshape(-1)
    bw = state["bandwidth"].reshape(-1)
    queue = state["queue_length"].reshape(-1)
    for idx in range(len(gpu)):
        lines.append(
            f"Node {idx}: gpu={gpu[idx]:.3f} mem={mem[idx]:.3f} bw={bw[idx]:.3f} queue={queue[idx]:.3f}"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=r"D:\\ac\\cleanrl\\checkpoints\\final.pt")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    args = parser.parse_args()

    device = resolve_torch_device(args.device, allow_cuda=args.cuda)
    print(f"device={device}")
    if torch.cuda.is_available():
        print(f"cuda_name={torch.cuda.get_device_name(0)}")

    num_nodes = 3
    num_models = 10

    env = SimulationEnv(
        SimulationConfig(
            num_nodes=num_nodes,
            history_length=8,
            max_steps=args.max_steps,
            seed=args.seed,
            num_models=num_models,
        )
    )

    encoder = StateEncoder(
        StateEncoderConfig(
            num_nodes=num_nodes,
            history_length=8,
            hidden_dim=128,
            embed_dim=128,
            action_dim=num_nodes,
            num_models=num_models,
            model_feature_dim=2,
        )
    ).to(device)
    actor = Actor(128, num_nodes, num_models).to(device)
    critic = Critic(128).to(device)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(args.checkpoint)

    checkpoint = load_checkpoint(args.checkpoint, encoder, actor, critic, device)
    encoder.eval()
    actor.eval()
    critic.eval()

    print(f"loaded_step={checkpoint.get('global_step', 0)}")
    print("policy loaded successfully")

    total_returns = []
    total_lengths = []
    total_utilities = []
    total_costs = []
    total_violations = []

    with torch.no_grad():
        for episode in range(args.episodes):
            state = env.reset()
            print(f"\n=== episode {episode + 1} ===")
            print(format_state(state))

            done = False
            episode_return = 0.0
            episode_length = 0
            action_counts = np.zeros(env.config.num_nodes, dtype=np.int32)
            last_info = None

            while not done and episode_length < args.max_steps:
                state_tensor = build_state_tensor(state, device)
                node_emb, model_emb, global_emb = encoder(state_tensor)
                joint_logits = actor(node_emb, model_emb, global_emb)
                node_probs, model_probs = actor.marginal_probabilities(joint_logits)
                joint_action = torch.argmax(joint_logits, dim=-1)
                node_action, model_action = actor.decode_action(joint_action)
                node_id = int(node_action.item())
                model_id = int(model_action.item())
                action_counts[node_id] += 1

                print(
                    f"step={episode_length:03d} node={node_id} model={model_id} node_probs={node_probs.squeeze(0).cpu().numpy().round(4).tolist()} model_top3={model_probs.squeeze(0).topk(min(3, num_models)).indices.cpu().numpy().tolist()}"
                )

                env.dispatch(node_id, model_id, intensity=1.0)
                next_state, reward, done, info = env.tick()

                episode_return += float(reward)
                episode_length += 1
                last_info = info
                state = next_state

            total_returns.append(episode_return)
            total_lengths.append(episode_length)
            total_utilities.append(float(last_info["utility"]) if last_info is not None else 0.0)
            total_costs.append(float(last_info["cost"]) if last_info is not None else 0.0)
            total_violations.append(float(last_info["violation"]) if last_info is not None else 0.0)

            print(f"episode_return={episode_return:.4f}")
            print(f"episode_length={episode_length}")
            print(f"action_counts={action_counts.tolist()}")
            if last_info is not None:
                print(
                    f"final_utility={last_info['utility']:.4f} final_cost={last_info['cost']:.4f} final_violation={last_info['violation']:.4f}"
                )

    print("\n=== summary ===")
    print(f"return_mean={float(np.mean(total_returns)):.4f}")
    print(f"return_std={float(np.std(total_returns)):.4f}")
    print(f"length_mean={float(np.mean(total_lengths)):.2f}")
    print(f"utility_mean={float(np.mean(total_utilities)):.4f}")
    print(f"cost_mean={float(np.mean(total_costs)):.4f}")
    print(f"violation_mean={float(np.mean(total_violations)):.4f}")


if __name__ == "__main__":
    main()
