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
        self.node_scorer = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.ReLU(),
            layer_init(nn.Linear(256, 1)),
        )
        self.model_net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 512)),
            nn.ReLU(),
            nn.LayerNorm(512),
            layer_init(nn.Linear(512, 512)),
            nn.ReLU(),
            nn.LayerNorm(512),
            layer_init(nn.Linear(512, num_models)),
        )

    def forward(self, node_emb, model_emb):
        # node_emb: (batch, num_nodes, obs_dim) — per-node state
        # model_emb: (batch, obs_dim) — global context
        batch, num_nodes, _ = node_emb.shape
        flat = node_emb.view(batch * num_nodes, -1)
        node_logits = self.node_scorer(flat).view(batch, num_nodes)
        model_logits = self.model_net(model_emb)
        return node_logits, model_logits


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
