#!/usr/bin/env python3
"""Run one real-image forward pass for an experiment branch without weights."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image
from torchvision.transforms import functional as transform_functional


def resolve_device(requested: Optional[str]) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def load_simplegrid(branch_root: Path, experiment: str) -> torch.nn.Module:
    detector_file = branch_root / "vgg-19" / "detector.py"
    spec = importlib.util.spec_from_file_location(f"aldpm_{experiment}_detector", detector_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {detector_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class_name = "VGG19SimpleGridDetector" if experiment == "vgg19" else "ResNet50SimpleGridDetector"
    return getattr(module, class_name)(pretrained=False)


def load_yolo(branch_root: Path, experiment: str) -> torch.nn.Module:
    sys.path.insert(0, str(branch_root))
    if experiment == "yolo26_native":
        from vision_models.yolo26_native import build_model

        wrapper = build_model(pretrained=False)
    elif experiment == "yolo26_mnv4":
        from vision_models.yolo26_mnv4 import build_model

        wrapper = build_model(pretrained_backbone=False)
    else:
        from vision_models.yolo26_effv2s import build_model

        wrapper = build_model(pretrained_backbone=False)
    return wrapper.model


def summarize(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, dict):
        return {str(key): summarize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [summarize(item) for item in value]
    return type(value).__name__


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        required=True,
        choices=("vgg19", "resnet50", "yolo26_native", "yolo26_mnv4", "yolo26_effv2s"),
    )
    parser.add_argument("--branch-root", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    image_size = 416 if args.experiment in {"vgg19", "resnet50"} else 640
    with Image.open(args.image) as loaded_image:
        image = loaded_image.convert("RGB")
        original_size = list(image.size)
        resized = transform_functional.resize(image, [image_size, image_size])
        tensor = transform_functional.to_tensor(resized).unsqueeze(0).to(device)

    if args.experiment in {"vgg19", "resnet50"}:
        model = load_simplegrid(args.branch_root, args.experiment)
    else:
        model = load_yolo(args.branch_root, args.experiment)
    model = model.to(device).eval()

    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model(tensor)
    synchronize(device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    result = {
        "experiment": args.experiment,
        "branch_root": str(args.branch_root),
        "image": str(args.image),
        "original_size": original_size,
        "input_shape": list(tensor.shape),
        "device": str(device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "elapsed_ms_single_cold_forward": round(elapsed_ms, 3),
        "output": summarize(output),
        "status": "passed",
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
