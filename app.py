import argparse

from env.simulation_env import SimulationConfig, SimulationEnv


def format_node_status(state):
    lines = []
    gpu = state["gpu_usage"]
    memory = state["memory_usage"]
    bandwidth = state["bandwidth"]
    queue = state["queue_length"]
    for idx in range(gpu.shape[0]):
        lines.append(
            f"Node {idx}: gpu={gpu[idx, 0]:.3f} mem={memory[idx, 0]:.3f} bw={bandwidth[idx, 0]:.3f} queue={queue[idx, 0]:.3f}"
        )
    return "\n".join(lines)


def print_dashboard(state, reward=None, info=None, done=None):
    print("-" * 60)
    print(format_node_status(state))
    if reward is not None:
        print(f"Reward: {reward:.4f}")
    if info is not None:
        print(
            f"Utility: {info['utility']:.4f} | Cost: {info['cost']:.4f} | Violation: {info['violation']:.4f}"
        )
    if done is not None:
        print(f"Done: {done}")
    print("-" * 60)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--history-length", type=int, default=8)
    args = parser.parse_args()

    env = SimulationEnv(
        SimulationConfig(
            num_nodes=args.nodes,
            history_length=args.history_length,
            max_steps=args.steps,
        )
    )
    state = env.reset()
    print("simulation started")
    print_dashboard(state)

    for _ in range(args.steps):
        command = input("enter action: dispatch <node_id> <intensity> | tick | reset | state | quit > ").strip()
        if command == "quit":
            break
        if command == "reset":
            state = env.reset()
            print("simulation reset")
            print_dashboard(state)
            continue
        if command == "state":
            print_dashboard(env.get_state())
            continue
        if command.startswith("dispatch"):
            parts = command.split()
            node_id = int(parts[1])
            intensity = float(parts[2]) if len(parts) > 2 else 1.0
            env.dispatch(node_id, model_id=0, intensity=intensity)
            print(f"queued dispatch for node {node_id} with intensity {intensity:.3f}")
            continue
        state, reward, done, info = env.tick()
        print_dashboard(state, reward=reward, info=info, done=done)
        if done:
            print("episode finished")
            state = env.reset()
            print_dashboard(state)


if __name__ == "__main__":
    main()
