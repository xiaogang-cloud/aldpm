import math

import torch
import torch.nn as nn


def layer_init(layer, std=1.0, bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Actor(nn.Module):
    def __init__(self, obs_dim, num_nodes, num_models):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_models = num_models
        self.node_proj = layer_init(nn.Linear(obs_dim, 256))
        self.model_proj = layer_init(nn.Linear(obs_dim, 256))
        self.global_proj = layer_init(nn.Linear(obs_dim, 256))
        self.joint_scorer = nn.Sequential(
            nn.Tanh(),
            layer_init(nn.Linear(256, 1)),
        )
        # A state-conditioned residual gives every model its own response to
        # global load/pressure. The shared pair scorer alone can change the
        # distribution while preserving the same model ranking.
        self.conditional_model_head = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, num_models), std=0.01),
        )

    def forward(self, node_emb, model_emb, global_emb):
        """Return logits for all ``num_nodes * num_models`` joint actions."""
        node_context = self.node_proj(node_emb).unsqueeze(2)
        model_context = self.model_proj(model_emb).unsqueeze(1)
        global_context = self.global_proj(global_emb).unsqueeze(1).unsqueeze(2)
        # Explicit state-action interactions are required here: with only an
        # additive global term, pressure can shift every model almost equally
        # and therefore cancel out in the softmax ranking.
        global_gate = torch.tanh(global_context)
        pair_context = (
            node_context
            + model_context
            + global_context
            + model_context * global_gate
            + node_context * global_gate
        )
        pair_logits = self.joint_scorer(pair_context).squeeze(-1)
        model_residual = self.conditional_model_head(global_emb).unsqueeze(1)
        return (pair_logits + model_residual).flatten(1)

    def decode_action(self, joint_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return joint_action // self.num_models, joint_action % self.num_models

    def marginal_probabilities(self, joint_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        joint = torch.softmax(joint_logits, dim=-1).view(-1, self.num_nodes, self.num_models)
        return joint.sum(dim=2), joint.sum(dim=1)


class Critic(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 512)),
            nn.ReLU(),
            nn.LayerNorm(512),
            layer_init(nn.Linear(512, 512)),
            nn.ReLU(),
            nn.LayerNorm(512),
            layer_init(nn.Linear(512, 1)),
        )

    def forward(self, x):
        return self.net(x)
