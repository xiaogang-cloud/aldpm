from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StateEncoderConfig:
    num_nodes: int = 3
    history_length: int = 8
    hidden_dim: int = 128
    embed_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    action_dim: int = 4
    performance_dim: int = 4
    num_models: int = 12
    model_feature_dim: int = 2


class NodeFeatureEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ModelEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiHeadNodeAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, node_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_nodes, _ = node_emb.shape
        q = self.q_proj(node_emb).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(node_emb).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(node_emb).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, num_nodes, self.hidden_dim)
        return self.out_proj(attn_output), attn_weights


class StateEncoder(nn.Module):
    def __init__(self, config: StateEncoderConfig):
        super().__init__()
        self.config = config
        self.temporal_encoder = NodeFeatureEncoder(5 + config.history_length, config.hidden_dim)
        self.performance_encoder = NodeFeatureEncoder(config.performance_dim, config.hidden_dim)
        self.fusion = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, config.num_nodes, config.hidden_dim))
        self.node_attention = MultiHeadNodeAttention(config.hidden_dim, config.num_heads)
        # Skip connection: raw node features → hidden_dim, so per-node state
        # (gpu/mem/bw/queue) directly informs node selection even after attention.
        self.skip_proj = nn.Linear(5 + config.history_length, config.hidden_dim)
        self.project = nn.Sequential(
            nn.Linear(config.hidden_dim, config.embed_dim),
            nn.ReLU(),
            nn.Linear(config.embed_dim, config.embed_dim),
        )
        # Gated attention pooling (Eq.14)
        self.attn_gate = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim // 2),
            nn.Tanh(),
            nn.Linear(config.embed_dim // 2, 1),
        )
        # Global projection f_ω (Eq.15)
        self.global_proj = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim),
            nn.ReLU(),
            nn.Linear(config.embed_dim, config.embed_dim),
        )
        self.pressure_fuse = nn.Linear(config.embed_dim + 1, config.embed_dim)
        self.model_encoder = ModelEncoder(config.model_feature_dim, config.hidden_dim)
        self.model_project = nn.Sequential(
            nn.Linear(config.hidden_dim, config.embed_dim),
            nn.ReLU(),
            nn.Linear(config.embed_dim, config.embed_dim),
        )
        self.last_attention_output: torch.Tensor | None = None
        self.last_attention_weights: torch.Tensor | None = None

    def _build_node_features(self, state: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gpu = state["gpu_usage"]
        memory = state["memory_usage"]
        bandwidth = state["bandwidth"]
        queue = state["queue_length"]
        history = state["load_history"]
        # pressure: shape (batch, num_nodes, 1) or fallback to zeros
        pressure = state.get("pressure")
        if pressure is None:
            pressure = torch.zeros(gpu.shape[0], gpu.shape[1], 1, device=gpu.device)
        elif pressure.dim() == 2:
            pressure = pressure.unsqueeze(-1)
        temporal = torch.cat([gpu, memory, bandwidth, queue, history, pressure], dim=-1)
        if "performance_matrix" in state:
            performance = state["performance_matrix"]
        else:
            performance = torch.zeros(
                temporal.shape[0], temporal.shape[1], self.config.performance_dim, device=temporal.device
            )
        if performance.dim() == 4:
            performance = performance.mean(dim=2)
        model_candidates = state.get("model_candidates")
        if model_candidates is None:
            model_candidates = torch.zeros(
                temporal.shape[0], self.config.num_models, self.config.model_feature_dim, device=temporal.device
            )
        return temporal, performance, model_candidates

    def forward(self, state: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        temporal, performance, model_candidates = self._build_node_features(state)
        temporal_emb = self.temporal_encoder(temporal)
        performance_emb = self.performance_encoder(performance)
        node_emb = self.fusion(torch.cat([temporal_emb, performance_emb], dim=-1))
        node_emb = node_emb + self.position_embedding[:, : node_emb.size(1), :]

        node_context, node_attn = self.node_attention(node_emb)
        # Raw-feature skip connection preserves per-node load signals
        # so the actor can dispatch to the least-loaded node.
        node_context = node_context + self.skip_proj(temporal)

        self.last_attention_output = node_context
        self.last_attention_weights = {"node": node_attn}

        # Per-node embeddings for node selection
        node_out = self.project(node_context)  # (batch, num_nodes, embed_dim)

        # Gated attention pooling (Eq.14-15)
        gate_scores = self.attn_gate(node_out)            # (batch, num_nodes, 1)
        attn_w = F.softmax(gate_scores, dim=1)            # α_i — learnable per-node weights
        pooled = (attn_w * node_out).sum(dim=1)           # ẑ_t = Σ α_i·ẽ_i

        pressure_mean = temporal[:, :, -1].mean(dim=1, keepdim=True)    # (B, 1)
        global_out = self.global_proj(pooled)
        global_out = self.pressure_fuse(torch.cat([global_out, pressure_mean], dim=-1))
        model_out = self.model_project(self.model_encoder(model_candidates))

        self.last_attention_weights["pool_gate"] = attn_w
        return node_out, model_out, global_out

    def encode_with_attention(self, state: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        node_out, model_out, global_out = self.forward(state)
        embedding = (node_out, model_out, global_out)
        return embedding, self.last_attention_output
