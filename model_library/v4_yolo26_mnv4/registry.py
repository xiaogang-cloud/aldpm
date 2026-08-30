"""Register timm MobileNetV4-Conv as a TorchVision-style staged backbone."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from timm import create_model
from torchvision.models._api import register_model
from model_library.vision_training import InputNormalize, load_model_weights_strict


_OFFLINE_PRETRAINED_PATH: Optional[Path] = None


def set_offline_pretrained_path(path: Optional[Path]) -> None:
    global _OFFLINE_PRETRAINED_PATH
    _OFFLINE_PRETRAINED_PATH = path


class _TorchVisionShell(nn.Module):
    """Expose timm stages in the child layout expected by Ultralytics TorchVision."""

    def __init__(self, features: nn.Sequential) -> None:
        super().__init__()
        self.features = features
        self.avgpool = nn.Identity()
        self.classifier = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


@register_model()
def aldpm_mobilenetv4_conv_medium(*, weights=None, progress: bool = True, **kwargs) -> nn.Module:
    """Build the official timm PyTorch MobileNetV4-Conv-Medium in five stages."""
    del progress, kwargs
    base = create_model("mobilenetv4_conv_medium", pretrained=False)
    if weights is not None:
        if _OFFLINE_PRETRAINED_PATH is None:
            raise RuntimeError("MobileNetV4 requires an offline pretrained backbone path")
        load_model_weights_strict(base, _OFFLINE_PRETRAINED_PATH)
    features = nn.Sequential(
        nn.Sequential(InputNormalize(), base.conv_stem, base.bn1),
        base.blocks[0],
        base.blocks[1],  # P3/8, 80 channels
        base.blocks[2],  # P4/16, 160 channels
        nn.Sequential(base.blocks[3], base.blocks[4]),  # P5/32, 960 channels
    )
    return _TorchVisionShell(features)
