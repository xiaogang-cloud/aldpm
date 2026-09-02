from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class LayerSpec:
    name: str
    layer_type: str
    in_channels: int
    out_channels: int
    stride: int
    kernel_size: int
    weight_size: int
    flops_g: float
    max_prune_ratio: float = 0.8
    min_channels: int = 8
    channel_multiple: int = 8

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "LayerSpec":
        result = cls(**value)
        if result.out_channels <= result.min_channels:
            raise ValueError(f"{result.name}: out_channels must exceed min_channels")
        if not 0 <= result.max_prune_ratio < 1:
            raise ValueError(f"{result.name}: max_prune_ratio must be in [0, 1)")
        return result

    def snap_action(self, raw_prune_ratio: float) -> tuple[float, int]:
        raw = float(np.clip(raw_prune_ratio, 0.0, self.max_prune_ratio))
        maximum_removed = self.out_channels - self.min_channels
        requested = min(maximum_removed, int(round(self.out_channels * raw)))
        multiple = max(1, self.channel_multiple)
        removed = (requested // multiple) * multiple
        removed = min(removed, maximum_removed)
        return removed / self.out_channels, removed

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class LayerwiseSearchSpace:
    """Paper Eq. (9), normalized for stable neural-network input."""

    STATE_DIM = 10

    def __init__(self, layers: Sequence[LayerSpec]):
        if not layers:
            raise ValueError("at least one prunable layer is required")
        self.layers = list(layers)
        self.total_flops_g = sum(layer.flops_g for layer in layers)
        self.max_in = max(layer.in_channels for layer in layers)
        self.max_out = max(layer.out_channels for layer in layers)
        self.max_weight = max(layer.weight_size for layer in layers)

    @classmethod
    def from_json(cls, path: str | Path) -> "LayerwiseSearchSpace":
        value = json.loads(Path(path).read_text())
        rows = value["layers"] if isinstance(value, dict) else value
        return cls([LayerSpec.from_dict(row) for row in rows])

    def state(self, index: int, reduced_flops_g: float, previous_action: float) -> np.ndarray:
        layer = self.layers[index]
        type_id = {"conv2d": 0.0, "linear": 0.5, "other": 1.0}.get(layer.layer_type.lower(), 1.0)
        return np.asarray(
            [
                index / max(len(self.layers) - 1, 1),
                type_id,
                layer.in_channels / self.max_in,
                layer.out_channels / self.max_out,
                layer.stride / 4.0,
                layer.kernel_size / 7.0,
                layer.weight_size / self.max_weight,
                reduced_flops_g / max(self.total_flops_g, 1e-12),
                previous_action,
                layer.max_prune_ratio,
            ],
            dtype=np.float32,
        )

    def strategy(self, raw_actions: Sequence[float]) -> list[dict[str, object]]:
        if len(raw_actions) != len(self.layers):
            raise ValueError("one action is required for each layer")
        result = []
        for layer, raw in zip(self.layers, raw_actions):
            ratio, removed = layer.snap_action(raw)
            result.append(
                {
                    "name": layer.name,
                    "prune_ratio": ratio,
                    "removed_channels": removed,
                    "kept_channels": layer.out_channels - removed,
                }
            )
        return result

    def estimated_reduced_flops(self, index: int, snapped_ratio: float) -> float:
        # This is state bookkeeping only. The probe's measured FLOPs is the terminal truth.
        return self.layers[index].flops_g * snapped_ratio
