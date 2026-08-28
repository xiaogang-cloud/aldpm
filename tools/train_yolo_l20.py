#!/usr/bin/env python3
"""Train any of the three YOLO26-family experiments from its YAML record."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def build_model(config: dict[str, Any]):
    model_id = config["model_id"]
    training = config["training"]
    if model_id == "yolo26_native":
        from vision_models.yolo26_native import build_model as factory

        return factory(pretrained_checkpoint=resolve_path(training["pretrained_checkpoint"]))
    if model_id == "yolo26_mnv4":
        from vision_models.yolo26_mnv4 import build_model as factory

        return factory(pretrained_backbone_path=resolve_path(training["pretrained_backbone_path"]))
    if model_id == "yolo26_effv2s":
        from vision_models.yolo26_effv2s import build_model as factory

        return factory(pretrained_backbone_path=resolve_path(training["pretrained_backbone_path"]))
    raise ValueError(f"unsupported YOLO experiment: {model_id}")


def register_custom_modules(model_id: str) -> None:
    if model_id == "yolo26_mnv4":
        import vision_models.yolo26_mnv4  # noqa: F401
    elif model_id == "yolo26_effv2s":
        import vision_models.yolo26_effv2s  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    training = config["training"]
    torch.backends.cuda.matmul.allow_tf32 = bool(training["tf32"])
    torch.backends.cudnn.allow_tf32 = bool(training["tf32"])
    data_yaml = resolve_path(config["dataset"]["data_yaml"])
    if not data_yaml.is_file():
        raise FileNotFoundError(f"prepare the shared dataset first; missing {data_yaml}")
    if args.resume is None:
        model = build_model(config)
    else:
        register_custom_modules(config["model_id"])
        model = YOLO(str(args.resume), task="detect")
    model.train(
        data=str(data_yaml),
        epochs=int(training["epochs"]),
        patience=int(training["early_stopping_patience"]),
        batch=int(training["batch_size"]),
        imgsz=int(config["input_size"][0]),
        device=args.device,
        workers=int(training["workers"]),
        optimizer=str(training["optimizer"]),
        lr0=float(training["learning_rate"]),
        lrf=float(training["minimum_lr_ratio"]),
        momentum=float(training["momentum"]),
        weight_decay=float(training["weight_decay"]),
        warmup_epochs=float(training["warmup_epochs"]),
        cos_lr=bool(training["cosine_scheduler"]),
        amp=bool(training["amp"]),
        nbs=int(training["nominal_batch_size"]),
        seed=int(training["seed"]),
        deterministic=bool(training["deterministic"]),
        cache=bool(training["cache_images"]),
        rect=False,
        multi_scale=False,
        single_cls=True,
        close_mosaic=int(training["augmentation"]["close_mosaic_epochs"]),
        mosaic=float(training["augmentation"]["mosaic"]),
        mixup=float(training["augmentation"]["mixup"]),
        fliplr=float(training["augmentation"]["horizontal_flip"]),
        hsv_h=float(training["augmentation"]["hsv_h"]),
        hsv_s=float(training["augmentation"]["hsv_s"]),
        hsv_v=float(training["augmentation"]["hsv_v"]),
        degrees=float(training["augmentation"]["degrees"]),
        translate=float(training["augmentation"]["translate"]),
        scale=float(training["augmentation"]["scale"]),
        shear=float(training["augmentation"]["shear"]),
        perspective=float(training["augmentation"]["perspective"]),
        project=str(resolve_path(training["output_root"])),
        name=config["model_id"],
        save_period=int(training["save_period"]),
        val=True,
        plots=True,
        resume=args.resume is not None,
    )


if __name__ == "__main__":
    main()
