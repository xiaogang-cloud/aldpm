import torch

from models.policy import Actor, Critic
from env.simulation_env import SimulationConfig, SimulationEnv
from models.state_encoder import StateEncoder, StateEncoderConfig
from utils.tensor_utils import build_state_tensor


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"selected_device={device}")
    if torch.cuda.is_available():
        print(f"cuda_device_name={torch.cuda.get_device_name(0)}")

    num_nodes = 3
    history_length = 8
    obs_dim = 128
    action_dim = 4

    env = SimulationEnv(
        SimulationConfig(
            num_nodes=num_nodes,
            history_length=history_length,
            max_steps=10,
            seed=1,
        )
    )

    encoder = StateEncoder(
        StateEncoderConfig(
            num_nodes=num_nodes,
            history_length=history_length,
            hidden_dim=128,
            embed_dim=obs_dim,
            action_dim=action_dim,
        )
    ).to(device)
    actor = Actor(obs_dim, action_dim).to(device)
    critic = Critic(obs_dim).to(device)

    print(f"encoder_device={next(encoder.parameters()).device}")
    print(f"actor_device={next(actor.parameters()).device}")
    print(f"critic_device={next(critic.parameters()).device}")

    state = env.reset()
    state_tensor = build_state_tensor(state, device)
    print(f"state_tensor_device={state_tensor['gpu_usage'].device}")

    with torch.no_grad():
        latent = encoder(state_tensor)
        logits = actor(latent)
        value = critic(latent)

    print(f"latent_device={latent.device}")
    print(f"logits_device={logits.device}")
    print(f"value_device={value.device}")
    print(f"latent_shape={tuple(latent.shape)}")
    print(f"logits_shape={tuple(logits.shape)}")
    print(f"value_shape={tuple(value.shape)}")


if __name__ == "__main__":
    main()
