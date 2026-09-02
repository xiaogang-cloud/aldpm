
import csv
import json
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

from models.policy import Actor, Critic
from utils.normalizer import RunningNormalizer
from utils.tensor_utils import build_state_tensor
from utils.checkpoint import save_checkpoint
from utils.device import resolve_torch_device
from env.simulation_env import SimulationConfig, SimulationEnv
from models.state_encoder import StateEncoder, StateEncoderConfig


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    mode: str = "sim"              # "sim" 模拟训练 / "real" 真实边缘节点在线训练
    nodes_config: str = ""         # 真实训练时的节点配置 JSON
    cuda: bool = True
    device: str = "auto"           # auto: CUDA -> Apple MPS -> CPU
    cuda_memory_fraction: float = 0.05  # hard cap per process; ~4.9 GiB on 96 GiB GPU
    obs_dim: int = 128
    num_nodes: int = 3
    num_models: int = 10
    model_catalog_path: str = "model_catalog.json"
    model_feature_dim: int = 2
    history_length: int = 8
    num_steps: int = 128
    total_timesteps: int = 400000
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.02
    model_state_diversity_coef: float = 0.0
    node_state_diversity_coef: float = 0.0
    model_oracle_coef: float = 0.0
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    num_minibatches: int = 4
    target_kl: float | None = None
    checkpoint_dir: str = "checkpoints"
    checkpoint_interval: int = 5000
    eval_interval: int = 5000
    eval_episodes: int = 5
    eval_max_steps: int = 1000
    log_dir: str = "logs"
    pressure_change_std: float = 0.25
    kappa: float = 4.0
    alpha: float = 5.0
    beta_cost: float = 0.15
    beta_vio: float = 0.5
    gamma_pressure: float = 2.0
    gamma_lat: float = 0.2
    heterogeneous_nodes: bool = False
    simulation_profile: str = "domain_randomized"
    simulation_episode_steps: int = 400
    early_stopping_patience: int = 0
    early_stopping_min_improvement: float = 1e-3
    attention_log_interval: int = 10
    resume: str = ""               # 从 checkpoint 恢复继续训练 (微调)
    tick_delay: float = 0.0        # 真实模式步间延迟 (秒), 0=不等直接取状态+推理
    frames_per_dispatch: int = 10  # 每次 dispatch 处理的帧数 (越少越快)
    sla_latency_ms: float = 200.0  # ResNet proxy pretraining; re-lock after Orin profiling
    idle_power_mw: float = 0.0
    power_sample_interval_ms: int = 100
    energy_reference_mj_per_frame: float = 100.0


class LogWriter:
    def __init__(self, log_dir: str, args: "Args"):
        os.makedirs(log_dir, exist_ok=True)
        self._training_path = os.path.join(log_dir, "training_log.csv")
        self._eval_path = os.path.join(log_dir, "eval_log.csv")
        self._config_path = os.path.join(log_dir, "config.json")
        self._training_file = open(self._training_path, "w", newline="")
        self._training_writer = csv.writer(self._training_file)
        self._training_written_header = False
        self._eval_file = open(self._eval_path, "w", newline="")
        self._eval_writer = csv.writer(self._eval_file)
        self._eval_written_header = False
        with open(self._config_path, "w") as f:
            json.dump(vars(args), f, indent=2)

    def log_training(self, **metrics):
        if not self._training_written_header:
            self._training_writer.writerow(list(metrics.keys()))
            self._training_written_header = True
        self._training_writer.writerow(list(metrics.values()))
        self._training_file.flush()

    def log_eval(self, **metrics):
        if not self._eval_written_header:
            self._eval_writer.writerow(list(metrics.keys()))
            self._eval_written_header = True
        self._eval_writer.writerow(list(metrics.values()))
        self._eval_file.flush()

    def close(self):
        self._training_file.close()
        self._eval_file.close()


def categorical_mutual_information(probabilities: torch.Tensor) -> torch.Tensor:
    """I(state; action) for a batch of categorical policy marginals."""
    probabilities = probabilities.clamp_min(1e-8)
    marginal = probabilities.mean(dim=0)
    marginal_entropy = -(marginal * marginal.log()).sum()
    conditional_entropy = -(
        probabilities * probabilities.log()
    ).sum(dim=-1).mean()
    return marginal_entropy - conditional_entropy


def catalog_model_oracle_scores(state: dict[str, torch.Tensor]) -> torch.Tensor:
    """Approximate immediate simulation reward for every catalog model."""
    candidates = state["model_candidates"]
    accuracy = candidates[..., 0]
    latency_ratio = candidates[..., 1].clamp_min(0.0)
    pressure = state["pressure"].mean(dim=1).squeeze(-1).clamp(0.0, 1.0)
    pressure = pressure.unsqueeze(-1)
    throughput = 1.0 - latency_ratio.clamp(max=1.0)
    # Energy is unavailable as a per-candidate state feature before Orin
    # profiling, so latency ratio is the documented synthetic proxy here.
    energy_proxy = latency_ratio.clamp(max=3.0)
    violation_proxy = (latency_ratio > 1.0).to(latency_ratio.dtype)
    return (
        4.0 * accuracy * (1.0 - pressure)
        + 2.0 * pressure * throughput
        - 0.2 * latency_ratio.clamp(max=3.0)
        - 0.15 * energy_proxy
        - 0.5 * violation_proxy
    )


def build_balanced_pressure_oracle_state(
    state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Copy a minibatch and balance pressure anchors by oracle target class."""
    oracle_state = dict(state)
    pressure = state["pressure"]
    dense_pressure = torch.linspace(
        0.05, 0.95, 181, device=pressure.device, dtype=pressure.dtype
    )
    probe_state = {
        "model_candidates": state["model_candidates"][:1].expand(
            dense_pressure.numel(), -1, -1
        ),
        "pressure": dense_pressure.view(-1, 1, 1).expand(-1, pressure.shape[1], -1),
    }
    with torch.no_grad():
        dense_targets = catalog_model_oracle_scores(probe_state).argmax(dim=-1)
        anchors = torch.stack([
            dense_pressure[dense_targets == target].mean()
            for target in torch.unique(dense_targets, sorted=True)
        ])
    balanced_pressure = anchors[
        torch.arange(pressure.shape[0], device=pressure.device) % anchors.numel()
    ].view(-1, 1, 1)
    oracle_state["pressure"] = balanced_pressure.expand_as(pressure)
    return oracle_state


def evaluate_policy(args, encoder, actor, normalizer, device):
    eval_env = SimulationEnv(
        SimulationConfig(
            num_nodes=args.num_nodes,
            history_length=args.history_length,
            max_steps=args.eval_max_steps,
            seed=args.seed + 1000,
            num_models=args.num_models,
            pressure_change_std=args.pressure_change_std,
            kappa=args.kappa,
            alpha=args.alpha,
            beta_cost=args.beta_cost,
            beta_vio=args.beta_vio,
            gamma_pressure=args.gamma_pressure,
            gamma_lat=args.gamma_lat,
            heterogeneous_nodes=args.heterogeneous_nodes,
            profile=args.simulation_profile,
            sla_latency_ms=args.sla_latency_ms,
            frames_per_dispatch=args.frames_per_dispatch,
            energy_reference_mj_per_frame=args.energy_reference_mj_per_frame,
            model_catalog_path=args.model_catalog_path,
        )
    )
    encoder_was_training = encoder.training
    actor_was_training = actor.training
    encoder.eval()
    actor.eval()
    episode_returns = []
    episode_lengths = []
    episode_utilities = []
    episode_costs = []
    episode_violations = []

    with torch.no_grad():
        for episode_idx in range(args.eval_episodes):
            raw_state = eval_env.reset()
            state = normalizer.normalize(raw_state)
            done = False
            episode_return = 0.0
            episode_length = 0
            utility_sum = 0.0
            cost_sum = 0.0
            violation_sum = 0.0

            while not done and episode_length < args.eval_max_steps:
                state_tensor = build_state_tensor(state, device)
                node_emb, model_emb, global_emb = encoder(state_tensor)
                joint_logits = actor(node_emb, model_emb, global_emb)
                joint_action = torch.argmax(joint_logits, dim=-1)
                node_action, model_action = actor.decode_action(joint_action)
                node_id = int(node_action.item())
                model_id = int(model_action.item())
                eval_env.dispatch(node_id, model_id, intensity=1.0)
                raw_next_state, reward, done, info = eval_env.tick()
                next_state = normalizer.normalize(raw_next_state)

                episode_return += float(reward)
                utility_sum += float(info["utility"])
                cost_sum += float(info["cost"])
                violation_sum += float(info["violation"])
                episode_length += 1
                state = next_state

            episode_returns.append(episode_return)
            episode_lengths.append(episode_length)
            episode_utilities.append(utility_sum / max(episode_length, 1))
            episode_costs.append(cost_sum / max(episode_length, 1))
            episode_violations.append(violation_sum / max(episode_length, 1))

    if encoder_was_training:
        encoder.train()
    if actor_was_training:
        actor.train()

    return {
        "return_mean": float(np.mean(episode_returns)) if episode_returns else 0.0,
        "return_std": float(np.std(episode_returns)) if episode_returns else 0.0,
        "length_mean": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
        "utility_mean": float(np.mean(episode_utilities)) if episode_utilities else 0.0,
        "cost_mean": float(np.mean(episode_costs)) if episode_costs else 0.0,
        "violation_mean": float(np.mean(episode_violations)) if episode_violations else 0.0,
    }


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.num_steps < 1 or args.num_minibatches < 1:
        raise ValueError("num_steps and num_minibatches must be positive")
    if args.num_steps % args.num_minibatches:
        raise ValueError("num_steps must be divisible by num_minibatches")
    if args.checkpoint_interval < 1 or args.eval_interval < 1:
        raise ValueError("checkpoint_interval and eval_interval must be positive")
    run_name = f"{args.exp_name}__{args.seed}__{int(time.time())}"
    log_writer = LogWriter(os.path.join(args.log_dir, run_name), args)
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{k}|{v}|" for k, v in vars(args).items()])))
    writer.add_text(
        "loss_definition",
        "actor_loss=clipped surrogate objective; critic_loss=MSE to returns; "
        "reward=accuracy+pressure_throughput-latency-energy-SLA_violation",
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = resolve_torch_device(args.device, allow_cuda=args.cuda)
    if device.type == "cuda":
        if not 0 < args.cuda_memory_fraction <= 1:
            raise ValueError("cuda_memory_fraction must be in (0, 1]")
        cuda_index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(
            args.cuda_memory_fraction, device=cuda_index
        )
        print(
            f"cuda_memory_fraction={args.cuda_memory_fraction:.3f} "
            f"device={torch.cuda.get_device_name(device)}"
        )

    if args.mode == "real":
        if not args.nodes_config:
            raise ValueError("真实模式需要 --nodes-config <path>")
        import json
        from deploy.ssh_client import SSHConnectionPool
        from deploy.node_manager import EnvChecker, ModelDeployer
        from deploy.real_env import RealDeployEnv
        with open(args.nodes_config, "r") as f:
            nodes_cfg = json.load(f)
        pool = SSHConnectionPool(nodes_cfg["nodes"])
        print("连接真实节点...")
        results = pool.connect_all()
        failed = [nid for nid, ok in results.items() if not ok]
        if failed:
            pool.close_all()
            raise RuntimeError(f"节点连接失败: {failed}，终止训练")

        # 阶段 2a: 环境检查
        print("\n检查 conda 环境...")
        env_checker = EnvChecker(pool)
        for nid in range(args.num_nodes):
            result = env_checker.check(nid)
            ok = result.get("env_ok") and result.get("packages_ok")
            status = "✓" if ok else "✗"
            errors = result.get("errors", [])
            print(f"  node{nid}: env={status}")
            if errors:
                for e in errors:
                    print(f"        错误: {e}")
            if not ok:
                pool.close_all()
                raise RuntimeError(f"node{nid} 环境检查失败: {errors}")

        # 阶段 2b: 文件检查
        print("\n检查模型文件...")
        catalog = json.load(open(args.model_catalog_path, "r"))
        model_map = {m["id"]: m["name"] for m in catalog}
        deployer = ModelDeployer(pool)
        for nid in range(args.num_nodes):
            status = deployer.check_readiness(nid, model_map)
            script_ok = status.get("infer_script", False)
            models_ok = all(status.get(f"model_{m['id']}", False) for m in catalog)
            n_models = sum(1 for m in catalog if status.get("model_" + str(m["id"]), False))
            print(f"  node{nid}: infer.py={'✓' if script_ok else '✗'}  models={n_models}/{len(catalog)}")
            if not script_ok or not models_ok:
                pool.close_all()
                missing = "infer.py" if not script_ok else f"models({n_models}/{len(catalog)})"
                raise RuntimeError(f"node{nid} 文件检查失败: 缺少 {missing}")
        print()

        sim_env = RealDeployEnv(pool, {
            "num_nodes": args.num_nodes, "num_models": args.num_models,
            "history_length": args.history_length, "max_steps": 1000,
            "tick_delay_seconds": args.tick_delay,
            "frames_per_dispatch": args.frames_per_dispatch,
            "kappa": args.kappa, "alpha": args.alpha,
            "beta_cost": args.beta_cost, "beta_vio": args.beta_vio,
            "gamma_pressure": args.gamma_pressure, "gamma_lat": args.gamma_lat,
            "sla_latency_ms": args.sla_latency_ms,
            "idle_power_mw": args.idle_power_mw,
            "power_sample_interval_ms": args.power_sample_interval_ms,
            "energy_reference_mj_per_frame": args.energy_reference_mj_per_frame,
            "model_catalog_path": args.model_catalog_path,
        })
    else:
        sim_env = SimulationEnv(
            SimulationConfig(
                num_nodes=args.num_nodes,
                history_length=args.history_length,
                max_steps=args.simulation_episode_steps,
                seed=args.seed,
                num_models=args.num_models,
                pressure_change_std=args.pressure_change_std,
                kappa=args.kappa,
                alpha=args.alpha,
                beta_cost=args.beta_cost,
                beta_vio=args.beta_vio,
                gamma_pressure=args.gamma_pressure,
                gamma_lat=args.gamma_lat,
                heterogeneous_nodes=args.heterogeneous_nodes,
                profile=args.simulation_profile,
                sla_latency_ms=args.sla_latency_ms,
                frames_per_dispatch=args.frames_per_dispatch,
                energy_reference_mj_per_frame=args.energy_reference_mj_per_frame,
                model_catalog_path=args.model_catalog_path,
            )
        )
    encoder = StateEncoder(
        StateEncoderConfig(
            num_nodes=args.num_nodes,
            history_length=args.history_length,
            hidden_dim=128,
            embed_dim=args.obs_dim,
            action_dim=args.num_nodes,
            num_models=args.num_models,
            model_feature_dim=args.model_feature_dim,
        )
    ).to(device)
    actor = Actor(args.obs_dim, args.num_nodes, args.num_models).to(device)
    critic = Critic(args.obs_dim).to(device)

    optimizer = optim.Adam(
        list(encoder.parameters()) + list(actor.parameters()) + list(critic.parameters()),
        lr=args.learning_rate,
        eps=1e-5,
    )

    print(f"encoder_device={next(encoder.parameters()).device}")
    print(f"actor_device={next(actor.parameters()).device}")
    print(f"critic_device={next(critic.parameters()).device}")

    start_time = time.time()
    global_step = 0
    cumulative_reward = 0.0
    normalizer = RunningNormalizer(momentum=0.001)

    # 加载 checkpoint 继续训练（微调）
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        encoder.load_state_dict(ckpt["encoder_state_dict"], strict=False)
        actor.load_state_dict(ckpt["actor_state_dict"])
        critic.load_state_dict(ckpt["critic_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = args.learning_rate
        normalizer_data = ckpt.get("normalizer", None)
        if normalizer_data is not None:
            normalizer.load_state_dict(normalizer_data)
        resume_step = ckpt.get("global_step", 0)
        global_step = int(resume_step)
        print(f"已加载 checkpoint: {args.resume} (step={resume_step})")

    raw_state = sim_env.reset()
    normalizer.update(raw_state)
    state = normalizer.normalize(raw_state)

    # real 模式用独立目录 realpth/{run_name}/
    if args.mode == "real":
        ckpt_dir = os.path.join("realpth", run_name)
    else:
        ckpt_dir = args.checkpoint_dir
    latest_checkpoint_path = os.path.join(ckpt_dir, "latest.pt")
    final_checkpoint_path = os.path.join(ckpt_dir, "final.pt")
    if args.mode == "real":
        print(f"checkpoint 目录: {ckpt_dir}")
    next_eval_step = args.eval_interval
    next_checkpoint_step = (
        (global_step // args.checkpoint_interval) + 1
    ) * args.checkpoint_interval

    while global_step < args.total_timesteps:
        # 每个 batch 前快速健康检查，节点失联则立即中止
        if args.mode == "real":
            failed = pool.check_health()
            if failed:
                pool.close_all()
                raise RuntimeError(f"节点失联: {failed}，终止训练 (step={global_step})")

        state_buffer = {
            key: torch.zeros((args.num_steps, *np.asarray(value).shape), dtype=torch.float32, device=device)
            for key, value in state.items()
        }
        joint_actions = torch.zeros((args.num_steps,), dtype=torch.long, device=device)
        joint_logprobs = torch.zeros((args.num_steps,), device=device)
        rewards = torch.zeros((args.num_steps,), device=device)
        dones = torch.zeros((args.num_steps,), device=device)
        values = torch.zeros((args.num_steps,), device=device)
        infos = []
        rollout_episode_returns = []
        rollout_episode_return = 0.0
        rollout_episode_length = 0

        for step in range(args.num_steps):
            with torch.no_grad():
                state_tensor = build_state_tensor(state, device)
                for key in state_buffer:
                    state_buffer[key][step] = state_tensor[key].squeeze(0)
                node_emb, model_emb, global_emb = encoder(state_tensor)
                joint_logits = actor(node_emb, model_emb, global_emb)
                joint_dist = Categorical(logits=joint_logits)
                joint_action = joint_dist.sample()
                joint_logprob = joint_dist.log_prob(joint_action)
                value = critic(global_emb).squeeze(-1)
                node_action, model_action = actor.decode_action(joint_action)

            joint_actions[step] = joint_action.detach()
            joint_logprobs[step] = joint_logprob.detach()
            values[step] = value.detach()

            node_id = int(node_action.item())
            model_id = int(model_action.item())
            sim_env.dispatch(node_id, model_id, intensity=1.0)
            raw_next_state, reward, done, info = sim_env.tick()
            normalizer.update(raw_next_state)
            rewards[step] = reward
            dones[step] = float(done)
            infos.append(info)
            cumulative_reward += reward
            rollout_episode_return += float(reward)
            rollout_episode_length += 1

            if done:
                rollout_episode_returns.append(rollout_episode_return)
                rollout_episode_return = 0.0
                rollout_episode_length = 0
                raw_reset_state = sim_env.reset()
                normalizer.update(raw_reset_state)
                state = normalizer.normalize(raw_reset_state)
            else:
                state = normalizer.normalize(raw_next_state)
            global_step += 1

        with torch.no_grad():
            next_state_tensor = build_state_tensor(state, device)
            _, _, next_global_emb = encoder(next_state_tensor)
            next_value = critic(next_global_emb).squeeze(-1)
            advantages = torch.zeros_like(rewards)
            lastgaelam = 0.0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - dones[t]
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + values

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        b_inds = np.arange(args.num_steps)
        minibatch_size = args.num_steps // args.num_minibatches
        clipfracs = []
        last_actor_loss = torch.tensor(0.0, device=device)
        last_critic_loss = torch.tensor(0.0, device=device)
        last_entropy = torch.tensor(0.0, device=device)
        last_model_state_mi = torch.tensor(0.0, device=device)
        last_node_state_mi = torch.tensor(0.0, device=device)
        last_model_oracle_loss = torch.tensor(0.0, device=device)

        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.num_steps, minibatch_size):
                end = start + minibatch_size
                mb_inds = b_inds[start:end]

                mb_state = {key: value[mb_inds] for key, value in state_buffer.items()}
                mb_joint_actions = joint_actions[mb_inds]
                mb_joint_logprobs = joint_logprobs[mb_inds]
                mb_advantages = advantages[mb_inds]
                mb_returns = returns[mb_inds]

                mb_node_emb, mb_model_emb, mb_global_emb = encoder(mb_state)
                joint_logits = actor(mb_node_emb, mb_model_emb, mb_global_emb)
                joint_dist = Categorical(logits=joint_logits)
                new_joint_logprob = joint_dist.log_prob(mb_joint_actions)
                entropy = joint_dist.entropy().mean()
                joint_probs = torch.softmax(joint_logits, dim=-1).view(
                    -1, args.num_nodes, args.num_models
                )
                node_policy_probs = joint_probs.sum(dim=2)
                model_policy_probs = joint_probs.sum(dim=1)
                model_state_mi = categorical_mutual_information(model_policy_probs)
                node_state_mi = categorical_mutual_information(node_policy_probs)
                if args.model_oracle_coef > 0:
                    oracle_state = build_balanced_pressure_oracle_state(mb_state)
                    oracle_node_emb, oracle_model_emb, oracle_global_emb = encoder(oracle_state)
                    oracle_joint_logits = actor(
                        oracle_node_emb, oracle_model_emb, oracle_global_emb
                    )
                    oracle_targets = catalog_model_oracle_scores(oracle_state).argmax(dim=-1)
                    model_logits = torch.logsumexp(
                        oracle_joint_logits.view(-1, args.num_nodes, args.num_models), dim=1
                    )
                    model_oracle_loss = F.cross_entropy(model_logits, oracle_targets)
                else:
                    model_oracle_loss = torch.zeros((), device=device)
                newvalue = critic(mb_global_emb).squeeze(-1)

                logratio = new_joint_logprob - mb_joint_logprobs
                ratio = logratio.exp()
                with torch.no_grad():
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                actor_loss = torch.max(pg_loss1, pg_loss2).mean()
                critic_loss = F.mse_loss(newvalue, mb_returns)
                loss = (
                    actor_loss
                    + args.vf_coef * critic_loss
                    - args.ent_coef * entropy
                    - args.model_state_diversity_coef * model_state_mi
                    - args.node_state_diversity_coef * node_state_mi
                    + args.model_oracle_coef * model_oracle_loss
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(encoder.parameters()) + list(actor.parameters()) + list(critic.parameters()),
                    args.max_grad_norm,
                )
                optimizer.step()

                last_actor_loss = actor_loss.detach()
                last_critic_loss = critic_loss.detach()
                last_entropy = entropy.detach()
                last_model_state_mi = model_state_mi.detach()
                last_node_state_mi = node_state_mi.detach()
                last_model_oracle_loss = model_oracle_loss.detach()

                if args.target_kl is not None:
                    approx_kl = ((ratio - 1) - logratio).mean()
                    if approx_kl > args.target_kl:
                        break

        state_for_logging = state
        state_tensor_for_logging = build_state_tensor(state_for_logging, device)
        with torch.no_grad():
            _ = encoder(state_tensor_for_logging)
            node_attn = encoder.last_attention_weights["node"]
            node_mean = node_attn.mean(dim=1)
            writer.add_scalar("attention/node_mean", node_mean.mean().item(), global_step)

            node_heatmap = node_attn[0].mean(dim=0)
            writer.add_image("attention_heatmap/node_mean", node_heatmap, global_step, dataformats="HW")
            for head_idx in range(min(node_attn.size(1), 4)):
                writer.add_scalar(
                    f"attention/node_head_{head_idx}",
                    node_attn[:, head_idx].mean().item(),
                    global_step,
                )
                writer.add_image(
                    f"attention_heatmap/node_head_{head_idx}",
                    node_attn[0, head_idx],
                    global_step,
                    dataformats="HW",
                )

        last_info = infos[-1] if infos else {"utility": 0.0, "cost": 0.0, "violation": 0.0}
        reward_term_means = {
            name: float(np.mean([
                float(info.get("reward_terms", {}).get(name, 0.0)) for info in infos
            ])) if infos else 0.0
            for name in ("accuracy", "pressure_bonus", "latency", "energy", "sla")
        }
        rollout_reward_mean = float(rewards.mean().item()) if len(rewards) > 0 else 0.0
        rollout_reward_sum = float(rewards.sum().item()) if len(rewards) > 0 else 0.0
        rollout_episode_return_mean = float(np.mean(rollout_episode_returns)) if rollout_episode_returns else 0.0
        writer.add_scalar("losses/actor_loss", last_actor_loss.item(), global_step)
        writer.add_scalar("losses/critic_loss", last_critic_loss.item(), global_step)
        writer.add_scalar("losses/entropy", last_entropy.item(), global_step)
        writer.add_scalar("policy/model_state_mi", last_model_state_mi.item(), global_step)
        writer.add_scalar("policy/node_state_mi", last_node_state_mi.item(), global_step)
        writer.add_scalar("policy/model_oracle_loss", last_model_oracle_loss.item(), global_step)
        writer.add_scalar("losses/clipfrac", float(np.mean(clipfracs)) if clipfracs else 0.0, global_step)
        writer.add_scalar("charts/utility", last_info["utility"], global_step)
        writer.add_scalar("charts/cost", last_info["cost"], global_step)
        writer.add_scalar("charts/violation", last_info["violation"], global_step)
        for name, value in reward_term_means.items():
            writer.add_scalar(f"reward_terms/{name}", value, global_step)
        writer.add_scalar("charts/reward", cumulative_reward, global_step)
        writer.add_scalar("charts/rollout_reward_mean", rollout_reward_mean, global_step)
        writer.add_scalar("charts/rollout_reward_sum", rollout_reward_sum, global_step)
        writer.add_scalar("charts/train_episode_return_mean", rollout_episode_return_mean, global_step)
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
        print(
            f"SPS: {int(global_step / (time.time() - start_time))} | actor_loss={last_actor_loss.item():.4f} | critic_loss={last_critic_loss.item():.4f} | entropy={last_entropy.item():.4f} | model_state_mi={last_model_state_mi.item():.4f} | node_state_mi={last_node_state_mi.item():.4f} | model_oracle_loss={last_model_oracle_loss.item():.4f} | rollout_reward_mean={rollout_reward_mean:.4f} | train_episode_return_mean={rollout_episode_return_mean:.4f} | utility={last_info['utility']:.4f} | cost={last_info['cost']:.4f} | violation={last_info['violation']:.4f}"
        )
        log_writer.log_training(
            global_step=global_step,
            actor_loss=last_actor_loss.item(),
            critic_loss=last_critic_loss.item(),
            entropy=last_entropy.item(),
            model_state_mi=last_model_state_mi.item(),
            node_state_mi=last_node_state_mi.item(),
            model_oracle_loss=last_model_oracle_loss.item(),
            clipfrac=float(np.mean(clipfracs)) if clipfracs else 0.0,
            utility=last_info["utility"],
            cost=last_info["cost"],
            violation=last_info["violation"],
            cumulative_reward=cumulative_reward,
            rollout_reward_mean=rollout_reward_mean,
            rollout_reward_sum=rollout_reward_sum,
            train_episode_return_mean=rollout_episode_return_mean,
            reward_accuracy=reward_term_means["accuracy"],
            reward_pressure_bonus=reward_term_means["pressure_bonus"],
            reward_latency=reward_term_means["latency"],
            reward_energy=reward_term_means["energy"],
            reward_sla=reward_term_means["sla"],
            SPS=int(global_step / (time.time() - start_time)),
            elapsed_seconds=time.time() - start_time,
        )

        if args.mode != "real" and global_step >= next_eval_step:
            eval_metrics = evaluate_policy(args, encoder, actor, normalizer, device)
            writer.add_scalar("eval/return_mean", eval_metrics["return_mean"], global_step)
            writer.add_scalar("eval/return_std", eval_metrics["return_std"], global_step)
            writer.add_scalar("eval/length_mean", eval_metrics["length_mean"], global_step)
            writer.add_scalar("eval/utility_mean", eval_metrics["utility_mean"], global_step)
            writer.add_scalar("eval/cost_mean", eval_metrics["cost_mean"], global_step)
            writer.add_scalar("eval/violation_mean", eval_metrics["violation_mean"], global_step)
            print(
                f"eval_return_mean={eval_metrics['return_mean']:.4f} | eval_return_std={eval_metrics['return_std']:.4f} | eval_length_mean={eval_metrics['length_mean']:.2f} | eval_utility_mean={eval_metrics['utility_mean']:.4f} | eval_cost_mean={eval_metrics['cost_mean']:.4f} | eval_violation_mean={eval_metrics['violation_mean']:.4f}"
            )
            log_writer.log_eval(
                global_step=global_step,
                eval_return_mean=eval_metrics["return_mean"],
                eval_return_std=eval_metrics["return_std"],
                eval_length_mean=eval_metrics["length_mean"],
                eval_utility_mean=eval_metrics["utility_mean"],
                eval_cost_mean=eval_metrics["cost_mean"],
                eval_violation_mean=eval_metrics["violation_mean"],
            )
            next_eval_step += args.eval_interval

        if global_step >= next_checkpoint_step:
            save_checkpoint(latest_checkpoint_path, encoder, actor, critic, optimizer, normalizer, args, global_step)
            print(f"saved checkpoint: {latest_checkpoint_path}")
            while next_checkpoint_step <= global_step:
                next_checkpoint_step += args.checkpoint_interval

    save_checkpoint(final_checkpoint_path, encoder, actor, critic, optimizer, normalizer, args, global_step)
    print(f"saved final checkpoint: {final_checkpoint_path}")
    print(f"logs saved to: {os.path.join(args.log_dir, run_name)}")
    log_writer.close()
    writer.close()
