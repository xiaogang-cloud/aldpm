#!/usr/bin/env python3
"""Evaluate any trained Ultralytics/YOLO26 detector with shared COCOeval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_library.vision_eval import CocoDetectionEvaluator, ImageRecord
from model_library.vision_eval.detrac import (
    filter_ignored_predictions,
    load_detrac_frames,
    load_detrac_manifest_frames,
)


def resolve_device(requested: Optional[str]) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def register_custom_modules(model_id: Optional[str]) -> None:
    from model_library.compat import register_legacy_checkpoint_modules
    register_legacy_checkpoint_modules(model_id or "yolo26_native")
    if model_id == "yolo26_mnv4":
        import model_library.vision_models.yolo26_mnv4  # noqa: F401
    elif model_id == "yolo26_effv2s":
        import model_library.vision_models.yolo26_effv2s  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--images-root", type=Path, default=None)
    parser.add_argument("--annotations-root", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--model-id",
        choices=("yolo26_native", "yolo26_mnv4", "yolo26_effv2s"),
        default=None,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=640)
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
    register_custom_modules(args.model_id)
    model = YOLO(str(args.checkpoint), task="detect")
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
            result = model.predict(
                source=image,
                imgsz=args.image_size,
                conf=args.score_threshold,
                iou=args.nms_iou,
                max_det=args.max_detections,
                device=device,
                verbose=False,
            )[0]

        if result.boxes is None:
            boxes, scores, class_ids = [], [], []
        else:
            boxes = result.boxes.xyxy.detach().cpu().tolist()
            scores = result.boxes.conf.detach().cpu().tolist()
            class_ids = [int(value) for value in result.boxes.cls.detach().cpu().tolist()]
        if any(class_id != 0 for class_id in class_ids):
            raise RuntimeError(
                "the UA-DETRAC experiment requires a one-class checkpoint with class index 0"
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
            prediction_labels=[1] * len(boxes),
        )

    metrics = evaluator.evaluate(args.output_dir)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
