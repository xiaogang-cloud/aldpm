#!/usr/bin/env python3
"""Evaluate a SimpleGrid detector on all UA-DETRAC frames with COCOeval."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torchvision.transforms import functional as transform_functional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision_eval import CocoDetectionEvaluator, ImageRecord
from vision_eval.detrac import (
    filter_ignored_predictions,
    load_detrac_frames,
    load_detrac_manifest_frames,
)
from vision_eval.simplegrid import decode_simplegrid, extract_state_dict


def resolve_device(requested: Optional[str]) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_detector(detector_file: Path, class_name: str, checkpoint_path: Path, device: torch.device):
    spec = importlib.util.spec_from_file_location("aldpm_evaluated_detector", detector_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import detector module from {detector_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    detector_class = getattr(module, class_name)
    model = detector_class(pretrained=False)
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(extract_state_dict(checkpoint), strict=True)
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--images-root", type=Path, default=None)
    parser.add_argument("--annotations-root", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--detector-file", type=Path, default=ROOT / "vgg-19" / "detector.py")
    parser.add_argument("--class-name", default="LightWeightCarDetector")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--score-threshold", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--ignore-ioa", type=float, default=0.5)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test only; omit for formal validation")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.manifest is None and (args.images_root is None or args.annotations_root is None):
        parser.error("provide --manifest, or both --images-root and --annotations-root")
    if args.manifest is not None and (args.images_root is not None or args.annotations_root is not None):
        parser.error("--manifest cannot be combined with XML image/annotation roots")

    device = resolve_device(args.device)
    model = load_detector(args.detector_file, args.class_name, args.checkpoint, device)
    frames = (
        load_detrac_manifest_frames(args.manifest)
        if args.manifest is not None
        else load_detrac_frames(args.images_root, args.annotations_root)
    )
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be positive")
        frames = frames[: args.limit]
    evaluator = CocoDetectionEvaluator(max_detections=args.max_detections)

    for image_id, frame in enumerate(frames, start=1):
        with Image.open(frame.image_path) as loaded_image:
            image = loaded_image.convert("RGB")
            original_width, original_height = image.size
            resized = transform_functional.resize(image, [args.image_size, args.image_size])
            image_tensor = transform_functional.to_tensor(resized)
            image_tensor = transform_functional.normalize(
                image_tensor,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ).unsqueeze(0).to(device)
        with torch.inference_mode():
            output = model(image_tensor).float().squeeze(0)
        boxes, scores = decode_simplegrid(
            output,
            original_width=original_width,
            original_height=original_height,
            score_threshold=args.score_threshold,
            nms_iou_threshold=args.nms_iou,
            max_detections=args.max_detections,
        )
        boxes, scores = filter_ignored_predictions(
            boxes,
            scores,
            frame.ignored_regions,
            ioa_threshold=args.ignore_ioa,
        )
        evaluator.add_image(
            ImageRecord(
                image_id=image_id,
                width=original_width,
                height=original_height,
                file_name=f"{frame.sequence}/{frame.image_path.name}",
            ),
            ground_truth_boxes=frame.boxes,
            prediction_boxes=boxes,
            prediction_scores=scores,
        )

    metrics = evaluator.evaluate(args.output_dir)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
