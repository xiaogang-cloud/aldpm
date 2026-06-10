import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np
import torch
from torch.distributions.categorical import Categorical

from models.policy import Actor, Critic
from env.env_adapter import EnvironmentAdapter, RealAdapter, RealEnvConfig, SimulationAdapter
from utils.normalizer import RunningNormalizer
from utils.tensor_utils import build_state_tensor
from utils.checkpoint import load_checkpoint
from env.simulation_env import SimulationConfig
from models.state_encoder import StateEncoder, StateEncoderConfig


def format_node_state(state, node_idx):
    gpu = state["gpu_usage"].reshape(-1)
    mem = state["memory_usage"].reshape(-1)
    bw = state["bandwidth"].reshape(-1)
    queue = state["queue_length"].reshape(-1)
    return f"N{node_idx}[gpu={gpu[node_idx]:.3f} mem={mem[node_idx]:.3f} bw={bw[node_idx]:.3f} q={queue[node_idx]:.3f}]"


def run_episode(env, encoder, actor, critic, device, max_steps, episode_idx, random_policy, normalizer, csv_writer, num_nodes=3, num_models=10):
    raw_state = env.reset()
    normalizer.update(raw_state)
    state = normalizer.normalize(raw_state)
    ep_return = 0.0
    ep_utility = 0.0
    ep_cost = 0.0
    ep_violation = 0.0
    ep_latency = 0.0
    ep_map = 0.0
    ep_policy_ms = 0.0
    action_counts = defaultdict(int)
    node_model_pairs = []

    for step in range(max_steps):
        if random_policy:
            node_probs_np = np.ones(num_nodes) / num_nodes
            model_probs_np = np.ones(num_models) / num_models
            node_id = np.random.randint(0, num_nodes)
            model_id = np.random.randint(0, num_models)
            value = None
        else:
            state_tensor = build_state_tensor(state, device)
            _t0 = time.perf_counter()
            with torch.no_grad():
                node_emb, model_emb = encoder(state_tensor)
                node_logits, model_logits = actor(node_emb, model_emb)
                node_probs = torch.softmax(node_logits, dim=-1)
                model_probs = torch.softmax(model_logits, dim=-1)
                value = critic(model_emb).squeeze(-1).item()
                node_id = int(torch.argmax(node_probs, dim=-1).item())
                model_id = int(torch.argmax(model_probs, dim=-1).item())
            _policy_ms = (time.perf_counter() - _t0) * 1000
            ep_policy_ms += _policy_ms
            node_probs_np = node_probs.squeeze(0).cpu().numpy()
            model_probs_np = model_probs.squeeze(0).cpu().numpy()

        action_counts[node_id] += 1
        node_model_pairs.append((node_id, model_id))

        env.dispatch(node_id, model_id, intensity=1.0)
        raw_next_state, reward, done, info = env.tick()
        normalizer.update(raw_next_state)
        next_state = normalizer.normalize(raw_next_state)

        ep_return += float(reward)
        ep_utility += float(info["utility"])
        ep_cost += float(info["cost"])
        ep_violation += float(info["violation"])
        latency_ms = float(info.get("avg_latency_ms", 0))
        ep_latency += latency_ms
        measured_mAP = float(info.get("measured_mAP", 0))
        ep_map += measured_mAP

        if csv_writer:
            row = {
                "episode": episode_idx,
                "step": step,
                "node_id": node_id,
                "model_id": model_id,
                "value": value,
                "reward": float(reward),
                "utility": float(info["utility"]),
                "cost": float(info["cost"]),
                "violation": float(info["violation"]),
                "efficiency": float(info.get("efficiency", 0)),
                "pressure": float(info.get("pressure", 0)),
                "latency_ms": latency_ms,
                "policy_ms": _policy_ms,
                "measured_mAP": measured_mAP,
            }
            for n, p in enumerate(node_probs_np):
                row[f"node_prob_{n}"] = float(p)
            for m, p in enumerate(model_probs_np):
                row[f"model_prob_{m}"] = float(p)
            csv_writer.writerow(row)

        state = next_state
        if done:
            break

    n_steps = step + 1
    return {
        "return": ep_return,
        "steps": n_steps,
        "avg_utility": ep_utility / n_steps,
        "avg_cost": ep_cost / n_steps,
        "avg_violation": ep_violation / n_steps,
        "avg_latency_ms": ep_latency / n_steps,
        "avg_map": ep_map / n_steps,
        "avg_policy_ms": ep_policy_ms / n_steps,
        "action_counts": dict(action_counts),
        "node_model_pairs": node_model_pairs,
    }


def human_readable(label, stats):
    """Print a single episode summary nicely."""
    print(f"  Episode {label}:")
    print(f"    return={stats['return']:+.2f}  steps={stats['steps']}")
    print(f"    avg_utility={stats['avg_utility']:.4f}  avg_cost={stats['avg_cost']:.4f}  avg_violation={stats['avg_violation']:.4f}  avg_latency={stats['avg_latency_ms']:.1f}ms  avg_mAP={stats['avg_map']:.4f}  avg_policy={stats['avg_policy_ms']:.2f}ms")
    print(f"    node_counts={stats['action_counts']}")
    unique_pairs = list(dict.fromkeys(stats["node_model_pairs"]))
    pair_s = " -> ".join(f"(N{n},M{m+1})" for n, m in unique_pairs[:20])
    if len(unique_pairs) > 20:
        pair_s += f" ... +{len(unique_pairs)-20} more"
    print(f"    dispatch_sequence ({len(unique_pairs)} unique): {pair_s}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--mode", type=str, default="env", choices=["env", "real"])
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--output-dir", type=str, default="inference_outputs")
    parser.add_argument("--verbose", action="store_true", help="print per-step details")
    # env overrides (use checkpoint values when not specified)
    parser.add_argument("--num-nodes", type=int, default=None)
    parser.add_argument("--num-models", type=int, default=None)
    parser.add_argument("--history-length", type=int, default=None)
    parser.add_argument("--obs-dim", type=int, default=None)
    parser.add_argument("--model-feature-dim", type=int, default=None)
    parser.add_argument("--process-count", type=int, default=None)
    parser.add_argument("--kappa", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta-cost", type=float, default=None)
    parser.add_argument("--beta-vio", type=float, default=None)
    parser.add_argument("--gamma-pressure", type=float, default=None)
    parser.add_argument("--gamma-lat", type=float, default=None)
    parser.add_argument("--pressure-change-std", type=float, default=None)
    parser.add_argument("--heterogeneous-nodes", action="store_true", default=None)
    parser.add_argument("--tick-delay", type=float, default=None)
    parser.add_argument("--nodes-config", type=str, default="nodes_template.json")
    parser.add_argument("--frames-per-dispatch", type=int, default=10)
    parser.add_argument("--backbone", type=str, default="vgg-19", choices=["vgg-19", "Resnet-50"],
                        help="模型骨干 (默认: vgg-19)")
    parser.add_argument("--model-catalog", type=str, default=None,
                        help="自定义 model_catalog.json 路径")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # ── load checkpoint & resolve config ──────────────────────────
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        ckpt_args = ckpt.get("args", {})
        global_step = ckpt.get("global_step", "?")
        normalizer_data = ckpt.get("normalizer", None)
        normalizer = RunningNormalizer()
        if normalizer_data is not None:
            normalizer.load_state_dict(normalizer_data)
    else:
        ckpt = None
        ckpt_args = {}
        global_step = "N/A"
        normalizer = RunningNormalizer()

    num_nodes = args.num_nodes or ckpt_args.get("num_nodes", 3)
    num_models = args.num_models or ckpt_args.get("num_models", 10)
    history_length = args.history_length or ckpt_args.get("history_length", 8)
    obs_dim = args.obs_dim or ckpt_args.get("obs_dim", 128)
    model_feature_dim = args.model_feature_dim or ckpt_args.get("model_feature_dim", 2)
    process_count = args.process_count or ckpt_args.get("process_count", 4)
    kappa = args.kappa if args.kappa is not None else ckpt_args.get("kappa", 2.0)
    alpha = args.alpha if args.alpha is not None else ckpt_args.get("alpha", 5.0)
    beta_cost = args.beta_cost if args.beta_cost is not None else ckpt_args.get("beta_cost", 0.3)
    beta_vio = args.beta_vio if args.beta_vio is not None else ckpt_args.get("beta_vio", 0.5)
    gamma_pressure = args.gamma_pressure if args.gamma_pressure is not None else ckpt_args.get("gamma_pressure", 5.0)
    gamma_lat = args.gamma_lat if args.gamma_lat is not None else ckpt_args.get("gamma_lat", 0.5)
    pressure_change_std = args.pressure_change_std if args.pressure_change_std is not None else ckpt_args.get("pressure_change_std", 0.25)
    heterogeneous_nodes = args.heterogeneous_nodes if args.heterogeneous_nodes is not None else ckpt_args.get("heterogeneous_nodes", False)
    tick_delay = args.tick_delay if args.tick_delay is not None else ckpt_args.get("tick_delay_seconds", 0.0)

    print(f"device={device}  mode={args.mode}  checkpoint_step={global_step}")
    print(f"config: nodes={num_nodes}  models={num_models}  history={history_length}  obs={obs_dim}  model_feat={model_feature_dim}")
    print(f"reward: κ={kappa}  α={alpha}  β_cost={beta_cost}  β_vio={beta_vio}  γ_p={gamma_pressure}  γ_lat={gamma_lat}")

    # ── create env ────────────────────────────────────────────────
    if args.mode == "real":
        import json
        from deploy.ssh_client import SSHConnectionPool
        from deploy.node_manager import EnvChecker, ModelDeployer
        from deploy.real_env import RealDeployEnv
        nodes_cfg_path = getattr(args, "nodes_config", "") or "nodes_template.json"
        with open(nodes_cfg_path, "r") as f:
            nodes_cfg = json.load(f)
        pool = SSHConnectionPool(nodes_cfg["nodes"])
        print("连接真实节点...")
        results = pool.connect_all()
        failed = [nid for nid, ok in results.items() if not ok]
        if failed:
            pool.close_all()
            raise RuntimeError(f"节点连接失败: {failed}")
        # 快速检查
        env_checker = EnvChecker(pool)
        for nid in range(num_nodes):
            r = env_checker.check(nid)
            if not (r.get("env_ok") and r.get("packages_ok")):
                pool.close_all()
                raise RuntimeError(f"node{nid} 环境未就绪: {r.get('errors')}")
        catalog = json.load(open("model_catalog.json", "r"))
        model_map = {m["id"]: m["name"] for m in catalog}
        deployer = ModelDeployer(pool)
        for nid in range(num_nodes):
            st = deployer.check_readiness(nid, model_map)
            if not st.get("infer_script") or not all(st.get(f"model_{m['id']}", False) for m in catalog):
                pool.close_all()
                raise RuntimeError(f"node{nid} 文件缺失")
        env = RealDeployEnv(pool, {
            "num_nodes": num_nodes, "num_models": num_models,
            "history_length": history_length, "max_steps": args.max_steps,
            "tick_delay_seconds": tick_delay,
            "frames_per_dispatch": getattr(args, "frames_per_dispatch", 10),
            "kappa": kappa, "alpha": alpha,
            "beta_cost": beta_cost, "beta_vio": beta_vio,
            "gamma_pressure": gamma_pressure, "gamma_lat": gamma_lat,
            "workspace_subdir": args.backbone,
            "model_catalog_path": args.model_catalog,
        })
        env._pool = pool  # 保存引用用于关闭
    else:
        env = SimulationAdapter(SimulationConfig(
            num_nodes=num_nodes, history_length=history_length,
            max_steps=args.max_steps, seed=args.seed, num_models=num_models,
            process_count=process_count, pressure_change_std=pressure_change_std,
            kappa=kappa, alpha=alpha, beta_cost=beta_cost, beta_vio=beta_vio,
            gamma_pressure=gamma_pressure, gamma_lat=gamma_lat, heterogeneous_nodes=heterogeneous_nodes,
            tick_delay_seconds=tick_delay,
        ))

    # ── model catalog ─────────────────────────────────────────────
    model_catalog = None
    if hasattr(env, "_env") and hasattr(env._env, "model_candidates"):
        model_catalog = env._env.model_candidates
    elif hasattr(env, "config") and hasattr(env.config, "num_models"):
        pass
    if model_catalog is not None:
        print("model_catalog (mAP, latency_ms):")
        for i, (m, lat) in enumerate(model_catalog):
            print(f"  M{i+1}: mAP={m:.2f}  latency={lat:.0f}ms")

    # ── load policy ───────────────────────────────────────────────
    if not args.random:
        if not args.checkpoint:
            raise ValueError("需要指定 --checkpoint <path> 或 --random")
        encoder = StateEncoder(StateEncoderConfig(
            num_nodes=num_nodes, history_length=history_length,
            hidden_dim=128, embed_dim=obs_dim, action_dim=num_nodes,
            num_models=num_models, model_feature_dim=model_feature_dim,
        )).to(device)
        actor = Actor(obs_dim, num_nodes, num_models).to(device)
        critic = Critic(obs_dim).to(device)
        load_checkpoint(args.checkpoint, encoder, actor, critic, device)
        encoder.eval()
        actor.eval()
        critic.eval()
    else:
        encoder = actor = critic = None

    # ── prepare output ────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "inference_steps.csv")
    csv_file = open(csv_path, "w", newline="")
    fieldnames = (
        ["episode", "step", "node_id", "model_id", "value", "reward", "utility", "cost", "violation", "efficiency", "pressure", "latency_ms", "policy_ms", "measured_mAP"]
        + [f"node_prob_{n}" for n in range(num_nodes)]
        + [f"model_prob_{m}" for m in range(num_models)]
    )
    csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    csv_writer.writeheader()

    # ── run episodes ──────────────────────────────────────────────
    all_stats = []
    for ep in range(args.episodes):
        if args.verbose:
            print(f"\n{'='*60}\n  Episode {ep+1}/{args.episodes}\n{'='*60}")
            raw_state = env.reset()
            normalizer.update(raw_state)
            state = normalizer.normalize(raw_state)
            for step in range(args.max_steps):
                for n in range(num_nodes):
                    print(f"  {format_node_state(state, n)}", end="")
                    if n < num_nodes - 1:
                        print("  | ", end="")
                print()
                if args.random:
                    node_probs_np = np.ones(num_nodes) / num_nodes
                    model_probs_np = np.ones(num_models) / num_models
                    node_id = np.random.randint(0, num_nodes)
                    model_id = np.random.randint(0, num_models)
                    value_str = "-"
                else:
                    state_tensor = build_state_tensor(state, device)
                    with torch.no_grad():
                        node_emb, model_emb = encoder(state_tensor)
                        node_logits, model_logits = actor(node_emb, model_emb)
                        node_probs = torch.softmax(node_logits, dim=-1)
                        model_probs = torch.softmax(model_logits, dim=-1)
                        value = critic(model_emb).squeeze(-1).item()
                        node_id = int(torch.argmax(node_probs, dim=-1).item())
                        model_id = int(torch.argmax(model_probs, dim=-1).item())
                    node_probs_np = node_probs.squeeze(0).cpu().numpy()
                    model_probs_np = model_probs.squeeze(0).cpu().numpy()
                    value_str = f"{value:+.4f}"
                probs_s = " | ".join(f"N{n}:{p:.3f}" for n, p in enumerate(node_probs_np))
                top3 = np.argsort(model_probs_np)[-3:][::-1]
                model_s = " | ".join(f"M{m+1}:{model_probs_np[m]:.3f}" for m in top3)
                print(f"    value={value_str}  node_probs=[{probs_s}]  model_top3=[{model_s}]")
                print(f"    >>> dispatch M{model_id+1} -> N{node_id}")
                env.dispatch(node_id, model_id, intensity=1.0)
                raw_next_state, reward, done, info = env.tick()
                normalizer.update(raw_next_state)
                next_state = normalizer.normalize(raw_next_state)
                print(f"    reward={reward:+.4f}  pressure={info.get('pressure',0):.3f}  U={info['utility']:.4f}  C={info['cost']:.4f}  V={info['violation']:.4f}  lat={info.get('avg_latency_ms',0):.0f}ms")
                state = next_state
                if done:
                    break
            stats = run_episode(env, encoder, actor, critic, device, args.max_steps, ep+1, args.random, normalizer, csv_writer=None, num_nodes=num_nodes, num_models=num_models)
        else:
            stats = run_episode(env, encoder, actor, critic, device, args.max_steps, ep+1, args.random, normalizer, csv_writer, num_nodes=num_nodes, num_models=num_models)

        all_stats.append(stats)
        human_readable(f"{ep+1}/{args.episodes}", stats)

    csv_file.close()

    # ── cross-episode summary ─────────────────────────────────────
    print(f"\n{'='*60}")
    print("  OVERALL SUMMARY")
    print(f"{'='*60}")
    returns = [s["return"] for s in all_stats]
    utilities = [s["avg_utility"] for s in all_stats]
    costs = [s["avg_cost"] for s in all_stats]
    violations = [s["avg_violation"] for s in all_stats]
    latencies = [s["avg_latency_ms"] for s in all_stats]
    maps = [s["avg_map"] for s in all_stats]
    policies = [s["avg_policy_ms"] for s in all_stats]
    print(f"  return:       {np.mean(returns):+.2f} ± {np.std(returns):.2f}")
    print(f"  avg_utility:  {np.mean(utilities):.4f} ± {np.std(utilities):.4f}")
    print(f"  avg_cost:     {np.mean(costs):.4f} ± {np.std(costs):.4f}")
    print(f"  avg_violation:{np.mean(violations):.4f} ± {np.std(violations):.4f}")
    print(f"  avg_latency:  {np.mean(latencies):.1f}ms ± {np.std(latencies):.1f}ms")
    print(f"  avg_mAP:      {np.mean(maps):.4f} ± {np.std(maps):.4f}")
    print(f"  avg_policy:   {np.mean(policies):.2f}ms ± {np.std(policies):.2f}ms")

    total_node_counts = defaultdict(int)
    total_pair_counts = defaultdict(int)
    for s in all_stats:
        for n, c in s["action_counts"].items():
            total_node_counts[n] += c
        for pair in s["node_model_pairs"]:
            total_pair_counts[pair] += 1
    print(f"  total_node_distribution: {dict(sorted(total_node_counts.items()))}")
    top_pairs = sorted(total_pair_counts.items(), key=lambda x: -x[1])[:10]
    pair_s = ", ".join(f"(N{n},M{m+1}):{c}" for (n, m), c in top_pairs)
    print(f"  top_node_model_pairs: {pair_s}")

    # ── save summary ──────────────────────────────────────────────
    summary_path = os.path.join(args.output_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"checkpoint: {args.checkpoint}  (step={global_step})\n")
        f.write(f"mode: {args.mode}  seed: {args.seed}\n")
        f.write(f"episodes: {args.episodes}  max_steps: {args.max_steps}  random: {args.random}\n")
        f.write(f"return_mean: {np.mean(returns):.4f}  return_std: {np.std(returns):.4f}\n")
        f.write(f"utility_mean: {np.mean(utilities):.4f}  cost_mean: {np.mean(costs):.4f}  violation_mean: {np.mean(violations):.4f}\n")
        f.write(f"avg_latency_ms: {np.mean(latencies):.1f} ± {np.std(latencies):.1f}\n")
        f.write(f"avg_mAP: {np.mean(maps):.4f} ± {np.std(maps):.4f}\n")
        f.write(f"avg_policy_ms: {np.mean(policies):.2f} ± {np.std(policies):.2f}\n")
        f.write(f"node_distribution: {dict(sorted(total_node_counts.items()))}\n")
        f.write(f"top_pairs: {pair_s}\n")
    print(f"\n  per-step csv saved to: {csv_path}")
    print(f"  summary saved to: {summary_path}")

    if args.mode == "real" and hasattr(env, "_pool"):
        env._pool.close_all()


if __name__ == "__main__":
    main()
