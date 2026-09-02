"""ALDPM 真实部署入口：连接三块 Jetson 板子，执行调度"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

from deploy.ssh_client import SSHConnectionPool
from deploy.node_manager import EnvChecker, ModelDeployer
from deploy.real_env import RealDeployEnv
from models.policy import Actor, Critic
from models.state_encoder import StateEncoder, StateEncoderConfig
from utils.tensor_utils import build_state_tensor
from utils.checkpoint import load_checkpoint
from utils.normalizer import RunningNormalizer
from utils.device import resolve_torch_device


# ── 默认节点配置 ─────────────────────────────────────────────────
DEFAULT_NODES = [
    {"node_id": 0, "name": "node0", "host": "192.168.1.101", "username": "jetson", "password": ""},
    {"node_id": 1, "name": "node1", "host": "192.168.1.102", "username": "jetson", "password": ""},
    {"node_id": 2, "name": "node2", "host": "192.168.1.103", "username": "jetson", "password": ""},
]

# ── 从 model_catalog.json 读取模型列表 ─────────────────────────
def load_model_catalog(path=None):
    import json
    if path is None:
        path = "model_catalog.json"
    with open(path, "r") as f:
        return json.load(f)


def load_node_config(config_path: str) -> list:
    """从 JSON 文件加载节点配置"""
    with open(config_path, "r") as f:
        config = json.load(f)
    return config.get("nodes", DEFAULT_NODES)


def step1_connect(args) -> SSHConnectionPool:
    """阶段 1：连接所有节点"""
    print("=" * 60)
    print("  阶段 1: SSH 连接")
    print("=" * 60)

    nodes = load_node_config(args.nodes_config) if args.nodes_config else DEFAULT_NODES
    pool = SSHConnectionPool(nodes)

    for nid in range(3):
        nc = pool.nodes.get(nid)
        if nc:
            print(f"  {nc.name}: {nc.host} @ {nc.username}")

    print()
    results = pool.connect_all()

    connected = sum(1 for v in results.values() if v)
    print(f"\n  已连接: {connected}/{len(results)}")
    return pool


def step2_check(pool: SSHConnectionPool, backbone: str = "vgg-19", catalog_path: str = None):
    """阶段 2：conda 环境 + 推理脚本 + 模型文件检查"""
    print("\n" + "=" * 60)
    print("  阶段 2: 远程就绪检查")
    print("=" * 60)

    # 2a: Conda 环境检查
    print("\n  [2a] Conda 环境")
    env_checker = EnvChecker(pool)
    env_ok_all = True
    for nid in range(3):
        nc = pool.get(nid)
        if nc is None or not nc.connected:
            print(f"    node{nid}: X 未连接")
            env_ok_all = False
            continue
        env_result = env_checker.check(nid)
        ok = env_result.get("env_ok") and env_result.get("packages_ok")
        errors = env_result.get("errors", [])
        status = "OK" if ok else "X"
        print(f"    node{nid}: env={status}  pkgs={status}")
        if errors:
            for e in errors:
                print(f"          错误: {e}")
        if not ok:
            env_ok_all = False
    if not env_ok_all:
        print("\n  X 环境未就绪，请先修复上述错误\n")
        return False

    # 2b: 文件检查
    print("\n  [2b] 文件检查")
    deployer = ModelDeployer(pool, workspace_subdir=backbone)

    all_ready = True
    for nid in range(3):
        nc = pool.get(nid)
        if nc is None or not nc.connected:
            print(f"  node{nid}: X 未连接")
            all_ready = False
            continue

        catalog = load_model_catalog(catalog_path)
        model_map = {m["id"]: m["name"] for m in catalog}
        status = deployer.check_readiness(nid, model_map)
        script_ok = status.get("infer_script", False)
        models_ok = all(status.get(f"model_{m['id']}", False) for m in catalog)
        torch_ok = status.get("torch_cuda", False)

        n_models = sum(1 for m in catalog if status.get("model_" + str(m["id"]), False))
        print(f"  node{nid}: infer.py={'OK' if script_ok else 'X'}  "
              f"models={n_models}/{len(catalog)}  torch_cuda={'OK' if torch_ok else 'X'}")

        if not script_ok:
            print(f"         缺少 vgg-19/infer.py")
            all_ready = False
        if not models_ok:
            missing = [m["name"] for m in catalog if not status.get(f"model_{m['id']}", False)]
            print(f"         checkpoints/ 缺少: {missing}")
            all_ready = False
        # 打印 catalog↔节点对应
        for m in catalog[:3]:
            ok = status.get(f"model_{m['id']}", False)
            print(f"         [{m['id']}] {m['name']}: {'OK' if ok else 'X'}")
        if len(catalog) > 3:
            print(f"         ... 共 {len(catalog)} 个模型")

    if all_ready:
        print("\n  All nodes ready")
    else:
        print("\n  部分节点未就绪，请先部署缺失文件")

    return all_ready


def step3_deploy_missing(pool: SSHConnectionPool, args):
    """阶段 2b：部署文件到远程节点"""
    print("\n" + "=" * 60)
    print("  阶段 2b: 部署文件")
    print("=" * 60)

    backbone = getattr(args, "backbone", "vgg-19")
    deployer = ModelDeployer(pool, workspace_subdir=backbone)

    if args.deploy_script:
        print(f"  部署推理脚本: {args.deploy_script}")
        for nid in range(3):
            ok = deployer.deploy_script(nid, args.deploy_script)
            print(f"    node{nid}: {'OK' if ok else 'X'}")

    if args.deploy_models:
        print(f"  部署模型目录: {args.deploy_models}")
        catalog = load_model_catalog(catalog_path)
        for m in catalog:
            fname = m["name"]
            local_path = os.path.join(args.deploy_models, fname)
            if not os.path.exists(local_path):
                print(f"    {fname}: 本地文件不存在，跳过")
                continue
            for nid in range(3):
                ok = deployer.deploy_model(nid, local_path, fname)
            print(f"    {fname}: 已部署到所有节点")


def confirm_ready(pool: SSHConnectionPool, args):
    """二次确认后检查，不通过则部署，再检查"""
    backbone = getattr(args, "backbone", "vgg-19")
    catalog_path = getattr(args, "model_catalog", None)
    if step2_check(pool, backbone, catalog_path):
        return True

    if args.deploy_script or args.deploy_models:
        step3_deploy_missing(pool, args)
        return step2_check(pool, backbone, catalog_path)

    return False


def step4_run(pool: SSHConnectionPool, args):
    """阶段 4：加载策略，进入调度循环"""
    print("\n" + "=" * 60)
    print("  阶段 4: 调度运行")
    print("=" * 60)

    # 加载策略
    device = resolve_torch_device(args.device, allow_cuda=args.cuda)
    print(f"  device={device}")

    normalizer = RunningNormalizer()

    if not args.random:
        ckpt_path = args.checkpoint or "checkpoints/latest.pt"
        if not os.path.exists(ckpt_path):
            print(f"  WARN checkpoint 不存在: {ckpt_path}，降级为随机调度")
            args.random = True
        else:
            encoder = StateEncoder(StateEncoderConfig(
                num_nodes=3, num_models=10, model_feature_dim=2,
                history_length=8, hidden_dim=128, embed_dim=128, action_dim=3,
            )).to(device)
            actor = Actor(128, 3, 10).to(device)
            critic = Critic(128).to(device)

            ckpt = load_checkpoint(ckpt_path, encoder, actor, critic, device)
            normalizer_data = ckpt.get("normalizer", None)
            if normalizer_data is not None:
                normalizer.load_state_dict(normalizer_data)

            encoder.eval(); actor.eval(); critic.eval()
            print(f"  策略已加载 (step={ckpt.get('global_step', '?')})")

    if args.random:
        print(f"  模式: 随机调度")

    backbone = getattr(args, "backbone", "vgg-19")
    model_catalog_path = getattr(args, "model_catalog", None)
    # 读 catalog 取 num_models
    cat_path = model_catalog_path or os.path.join(os.path.dirname(__file__), "model_catalog.json")
    with open(cat_path, "r") as f:
        cat = json.load(f)
    num_models = len(cat)

    # 创建环境
    env = RealDeployEnv(pool, {
        "num_nodes": 3, "num_models": num_models, "history_length": 8,
        "max_steps": args.max_steps, "tick_delay_seconds": args.tick_delay,
        "total_video_frames": args.total_video_frames,
        "frames_per_dispatch": args.frames_per_dispatch,
        "kappa": 2.0, "alpha": 5.0, "beta_cost": 0.5, "beta_vio": 1.0,
        "gamma_pressure": 2.0, "gamma_lat": 0.5,
        "workspace_subdir": backbone,
        "model_catalog_path": model_catalog_path,
        "sla_latency_ms": args.sla_ms,
        "idle_power_mw": args.idle_power_mw,
        "power_sample_interval_ms": args.power_sample_interval_ms,
        "energy_reference_mj_per_frame": args.energy_reference_mj_per_frame,
    })

    print(f"\n  调度循环启动 (max_steps={args.max_steps}, delay={args.tick_delay}s)")
    print(f"  模型库:")
    for i, (mAP, lat) in enumerate(env.model_candidates):
        print(f"    M{i+1}: mAP={mAP:.2f}  latency={lat:.0f}ms")
    print()

    # 提前预热所有节点，让首次调度就享受暖 GPU
    env.prewarm_all()

    # 调度循环
    raw_state = env.get_state()
    normalizer.update(raw_state)
    state = normalizer.normalize(raw_state)

    ep_return = 0.0
    for step in range(args.max_steps):
        if args.random:
            # 随机调度：均匀随机选节点和模型
            node_id = random.randint(0, 2)
            model_id = random.randint(0, 9)
            value = 0.0
            node_probs = np.array([0.333, 0.333, 0.333])
            model_probs = np.array([0.1] * 10)
            top3 = random.sample(range(10), 3)
        else:
            # 构建状态 → 策略推理
            state_t = build_state_tensor(state, device)
            with torch.no_grad():
                node_emb, model_emb, global_emb = encoder(state_t)
                joint_logits = actor(node_emb, model_emb, global_emb)
                joint_action = torch.argmax(joint_logits, dim=-1)
                node_action, model_action = actor.decode_action(joint_action)
                node_id = int(node_action.item())
                model_id = int(model_action.item())
                value = critic(global_emb).item()
                node_prob_t, model_prob_t = actor.marginal_probabilities(joint_logits)
            node_probs = node_prob_t.squeeze(0).cpu().numpy()
            model_probs = model_prob_t.squeeze(0).cpu().numpy()
            top3 = np.argsort(model_probs)[-3:][::-1]

        print(f"\n  step={step:03d}  pressure={env.current_pressure:.3f}  value={value:.2f}")
        print(f"  node_probs: N0={node_probs[0]:.3f} N1={node_probs[1]:.3f} N2={node_probs[2]:.3f}")
        print(f"  model_top3: " + " | ".join(f"M{m+1}:{model_probs[m]:.3f}" for m in top3))

        # 执行调度
        env.dispatch(node_id, model_id)
        raw_next_state, reward, done, info = env.tick()
        normalizer.update(raw_next_state)
        next_state = normalizer.normalize(raw_next_state)

        ep_return += reward
        print(
            f"  reward={reward:+.4f} U={info['utility']:.4f} C={info['cost']:.4f} "
            f"SLA-V={info['violation']:.0f} infer={info['inference_latency_ms']:.0f}ms "
            f"e2e={info['e2e_latency_ms']}ms energy/frame={info['energy_per_frame_mj']}mJ"
        )

        state = next_state
        if done:
            break

    print(f"\n  调度结束: return={ep_return:.2f}")


def main():
    parser = argparse.ArgumentParser(description="ALDPM 真实部署调度系统")
    parser.add_argument("--nodes-config", type=str, default=None, help="节点配置 JSON 文件")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/latest.pt")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--tick-delay", type=float, default=20.0)
    parser.add_argument("--total-video-frames", type=int, default=1000, help="视频总帧数，耗尽后自动循环绕回")
    parser.add_argument("--frames-per-dispatch", type=int, default=100, help="每次调度处理多少帧")
    parser.add_argument("--sla-ms", type=float, default=100.0, help="锁定的端到端 SLA (ms)")
    parser.add_argument("--idle-power-mw", type=float, default=0.0, help="目标板空闲功耗基线")
    parser.add_argument("--power-sample-interval-ms", type=int, default=100)
    parser.add_argument("--energy-reference-mj-per-frame", type=float, default=None,
                        help="可选：将真实能耗归一化为训练 cost 的参考值")
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--random", action="store_true", help="随机调度（不用RL策略）")
    parser.add_argument("--backbone", type=str, default="vgg-19", choices=["vgg-19", "Resnet-50"],
                        help="模型骨干 (默认: vgg-19)")
    parser.add_argument("--model-catalog", type=str, default=None,
                        help="自定义 model_catalog.json 路径")
    parser.add_argument("--deploy-script", type=str, default=None, help="本地推理脚本路径")
    parser.add_argument("--deploy-models", type=str, default=None, help="本地模型目录路径 (modelprunes/)")
    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════╗")
    print("║       ALDPM 真实部署调度系统                         ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    # 阶段 1: 连接
    pool = step1_connect(args)
    if not any(nc.connected for nc in pool.nodes.values()):
        print("\nX 没有节点连接成功，退出")
        sys.exit(1)

    # 阶段 2-3: 检查 + 部署
    if not args.skip_check:
        ready = confirm_ready(pool, args)
        if not ready:
            print("\nX 远程环境未就绪，请在部署缺失文件后重试")
            pool.close_all()
            sys.exit(1)

        # 二次确认
        ans = input("\n>>> 所有检查通过，是否开始调度？(y/N) ").strip().lower()
        if ans not in ("y", "yes"):
            print("  已取消")
            pool.close_all()
            return

    # 阶段 4: 运行
    try:
        step4_run(pool, args)
    except KeyboardInterrupt:
        print("\n\n  用户中断")
    finally:
        pool.close_all()
        print("  连接已关闭")


if __name__ == "__main__":
    main()
