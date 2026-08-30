"""Offline-only pretrained-weight loading shared by the five vision experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Union

import torch
import torch.nn as nn


def load_tensor_state_dict(path: Union[str, Path]) -> Mapping[str, torch.Tensor]:
    """Load tensors without allowing arbitrary pickled Python objects."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"missing offline pretrained weights: {source}; unpack pretrained_weights_bundle.tar.gz"
        )
    if source.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError("safetensors is required to load this pretrained backbone") from exc
        state_dict = load_file(str(source), device="cpu")
    else:
        try:
            state_dict = torch.load(source, map_location="cpu", weights_only=True)
        except TypeError as exc:
            raise RuntimeError("PyTorch with weights_only support is required") from exc
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise TypeError(f"{source} does not contain a state_dict")
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state_dict.items()):
        raise TypeError(f"{source} contains non-tensor checkpoint objects")
    return state_dict


def load_model_weights_strict(model: nn.Module, path: Union[str, Path]) -> None:
    """Load an exact model state dict and reject missing or unexpected parameters."""
    model.load_state_dict(load_tensor_state_dict(path), strict=True)


class InputNormalize(nn.Module):
    """Apply ImageNet normalization inside a backbone fed Ultralytics [0, 1] tensors."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return (value - self.mean) / self.std
