"""YOLO26 neck/head with the official TorchVision EfficientNetV2-S backbone."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
from ultralytics import YOLO

from . import registry as effv2s_registry


MODEL_ID = "yolo26_effv2s"
ULTRALYTICS_COMMIT = "4b39631bbd59ebc9fb71d2fc524549809b278a1e"
TORCHVISION_COMMIT = "3ac97aa9120137381ed1060f37237e44485ac2aa"
CONFIG_DIR = Path(__file__).resolve().parents[2] / "runtime/configs/v5_yolo26_effv2s/configs"


def resolve_device(requested: Optional[str] = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class TrainConfig:
    data: str
    epochs: int = 100
    image_size: int = 640
    batch_size: int = 16
    device: Optional[str] = None
    workers: int = 8
    project: str = "model_library/logs/runs/aldpm"
    name: str = MODEL_ID
    pretrained_backbone_path: Optional[str] = None


def build_model(
    *,
    pretrained_backbone: bool = True,
    pretrained_backbone_path: Optional[Path] = None,
) -> YOLO:
    filename = "yolo26_effv2s.yaml" if pretrained_backbone else "yolo26_effv2s_scratch.yaml"
    if pretrained_backbone and pretrained_backbone_path is None:
        raise RuntimeError("EfficientNetV2-S requires an offline pretrained_backbone_path")
    effv2s_registry.set_offline_pretrained_path(pretrained_backbone_path)
    try:
        model = YOLO(CONFIG_DIR / filename, task="detect")
    finally:
        effv2s_registry.set_offline_pretrained_path(None)
    validate_contract(model)
    return model


def validate_contract(model: YOLO) -> None:
    yaml = model.model.yaml
    if not yaml.get("end2end", False) or yaml.get("reg_max") != 1:
        raise RuntimeError("custom model must preserve the YOLO26 end-to-end DFL-free head")
    detect = model.model.model[-1]
    if not detect.end2end or detect.nl != 3:
        raise RuntimeError("custom model must detect from exactly P3, P4 and P5")


def train(config: TrainConfig, *, pretrained_backbone: bool = True) -> Any:
    return build_model(
        pretrained_backbone=pretrained_backbone,
        pretrained_backbone_path=(
            Path(config.pretrained_backbone_path) if config.pretrained_backbone_path else None
        ),
    ).train(
        data=config.data,
        epochs=config.epochs,
        imgsz=config.image_size,
        batch=config.batch_size,
        device=resolve_device(config.device),
        workers=config.workers,
        project=config.project,
        name=config.name,
    )


def model_spec() -> dict[str, object]:
    return {
        "model_id": MODEL_ID,
        "family": "yolo26",
        "backbone": "efficientnet_v2_s",
        "backbone_source": "pytorch/vision",
        "backbone_commit": TORCHVISION_COMMIT,
        "neck": "yolo26_fpn_pan",
        "detection_head": "yolo26_end2end_detect",
        "ultralytics_commit": ULTRALYTICS_COMMIT,
        "feature_contract": {"P3": [64, 8], "P4": [160, 16], "P5": [1280, 32]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scratch-backbone", action="store_true")
    parser.add_argument("--pretrained-backbone-path", default=None)
    args = parser.parse_args()
    train(
        TrainConfig(
            args.data,
            args.epochs,
            args.imgsz,
            args.batch,
            args.device,
            args.workers,
            pretrained_backbone_path=args.pretrained_backbone_path,
        ),
        pretrained_backbone=not args.scratch_backbone,
    )


if __name__ == "__main__":
    main()
