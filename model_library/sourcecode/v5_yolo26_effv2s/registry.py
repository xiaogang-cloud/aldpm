"""Register an offline, ImageNet-normalized EfficientNetV2-S backbone."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s
from torchvision.models._api import register_model

from model_library.vision_training import InputNormalize, load_model_weights_strict


_OFFLINE_PRETRAINED_PATH: Optional[Path] = None


def set_offline_pretrained_path(path: Optional[Path]) -> None:
    global _OFFLINE_PRETRAINED_PATH
    _OFFLINE_PRETRAINED_PATH = path


class _TorchVisionShell(nn.Module):
    def __init__(self, features: nn.Sequential) -> None:
        super().__init__()
        self.features = features
        self.avgpool = nn.Identity()
        self.classifier = nn.Identity()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.features(value)


@register_model()
def aldpm_efficientnet_v2_s(*, weights=None, progress: bool = True, **kwargs) -> nn.Module:
    del progress, kwargs
    base = efficientnet_v2_s(weights=None)
    if weights is not None:
        if _OFFLINE_PRETRAINED_PATH is None:
            raise RuntimeError("EfficientNetV2-S requires an offline pretrained backbone path")
        load_model_weights_strict(base, _OFFLINE_PRETRAINED_PATH)
    stages = list(base.features.children())
    stages[0] = nn.Sequential(InputNormalize(), stages[0])
    return _TorchVisionShell(nn.Sequential(*stages))
