"""Pinned official Ultralytics YOLO26m integration."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
from ultralytics import YOLO


MODEL_ID = "yolo26_native"
SOURCE_COMMIT = "4b39631bbd59ebc9fb71d2fc524549809b278a1e"
SOURCE_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "ultralytics"


def resolve_device(requested: Optional[str] = None) -> str:
    """Use CUDA for servers, MPS only as a verified fallback, then CPU."""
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
    project: str = "runs/aldpm"
    name: str = MODEL_ID
    workers: int = 8
    pretrained_checkpoint: Optional[str] = None


def build_model(
    *,
    pretrained: bool = True,
    pretrained_checkpoint: Optional[Path] = None,
) -> YOLO:
    """Build the official medium-scale architecture, optionally with official weights."""
    if pretrained and pretrained_checkpoint is None:
        raise RuntimeError("pretrained YOLO26m requires an offline pretrained_checkpoint path")
    source = str(pretrained_checkpoint) if pretrained else "yolo26m.yaml"
    model = YOLO(source, task="detect")
    validate_contract(model)
    return model


def validate_contract(model: YOLO) -> None:
    yaml = model.model.yaml
    if not yaml.get("end2end", False):
        raise RuntimeError("YOLO26 integration must keep the official end-to-end head")
    if yaml.get("reg_max") != 1:
        raise RuntimeError("YOLO26 integration must keep DFL-free reg_max=1")
    if len(yaml.get("backbone", [])) != 11:
        raise RuntimeError("unexpected YOLO26 backbone revision")


def train(config: TrainConfig, *, pretrained: bool = True) -> Any:
    model = build_model(
        pretrained=pretrained,
        pretrained_checkpoint=(Path(config.pretrained_checkpoint) if config.pretrained_checkpoint else None),
    )
    return model.train(
        data=config.data,
        epochs=config.epochs,
        imgsz=config.image_size,
        batch=config.batch_size,
        device=resolve_device(config.device),
        project=config.project,
        name=config.name,
        workers=config.workers,
    )


def model_spec() -> dict[str, object]:
    return {
        "model_id": MODEL_ID,
        "family": "yolo26",
        "backbone": "official_c3k2_sppf_c2psa",
        "neck": "official_yolo26_fpn_pan",
        "detection_head": "official_yolo26_end2end_detect",
        "scale": "m",
        "source_repository": "https://github.com/ultralytics/ultralytics.git",
        "source_commit": SOURCE_COMMIT,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pretrained-checkpoint", default=None)
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    train(
        TrainConfig(
            data=args.data,
            epochs=args.epochs,
            image_size=args.imgsz,
            batch_size=args.batch,
            device=args.device,
            workers=args.workers,
            pretrained_checkpoint=args.pretrained_checkpoint,
        ),
        pretrained=not args.scratch,
    )


if __name__ == "__main__":
    main()
