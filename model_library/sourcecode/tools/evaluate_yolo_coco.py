#!/usr/bin/env python3
"""Evaluate any trained Ultralytics/YOLO26 detector with shared COCOeval."""

from __future__ import annotations

import argparse
import json
import sys
import time
import os
from itertools import groupby
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_library.vision_eval import CocoDetectionEvaluator, ImageRecord
from model_library.vision_eval.batching import ordered_batches
from model_library.vision_eval.detrac import (
    filter_ignored_labeled_predictions,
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
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if os.environ.get("ALDPM_STRICT_FP32") == "1":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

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
    categories = {int(class_id) + 1: str(name) for class_id, name in model.names.items()}
    evaluator = CocoDetectionEvaluator(categories=categories, max_detections=args.max_detections)
    started = time.monotonic()

    def load(item):
        image_id, frame = item
        with Image.open(frame.image_path) as loaded:
            return image_id, frame, loaded.convert("RGB")

    last_progress = 0
    for batch in ordered_batches(enumerate(frames, start=1), load, args.batch_size, args.workers):
        # Keep same-shape groups: mixed shapes would silently change YOLO rect padding.
        for _, group in groupby(batch, key=lambda item: item[2].size):
            group = list(group)
            results = model.predict(
                source=[item[2] for item in group], imgsz=args.image_size,
                conf=args.score_threshold, iou=args.nms_iou, max_det=args.max_detections,
                device=device, verbose=False, half=False, rect=True,
            )
            if len(results) != len(group):
                raise ValueError("model output batch length mismatch")
            for (image_id, frame, image), result in zip(group, results):
                original_width, original_height = image.size
                if result.boxes is None:
                    boxes, scores, class_ids = [], [], []
                else:
                    boxes = result.boxes.xyxy.detach().cpu().tolist()
                    scores = result.boxes.conf.detach().cpu().tolist()
                    class_ids = [int(value) for value in result.boxes.cls.detach().cpu().tolist()]
                boxes, scores, class_ids = filter_ignored_labeled_predictions(
                    boxes,
                    scores,
                    class_ids,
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
                    ground_truth_labels=frame.labels,
                    prediction_boxes=boxes,
                    prediction_scores=scores,
                    prediction_labels=[class_id + 1 for class_id in class_ids],
                )
        completed = batch[-1][0]
        if completed - last_progress >= 500 or completed == len(frames):
            print(f"Inference {completed}/{len(frames)}, elapsed={time.monotonic() - started:.1f}s", flush=True)
            last_progress = completed

    inference_seconds = time.monotonic() - started
    metrics = evaluator.evaluate(args.output_dir)
    (args.output_dir / "performance.json").write_text(json.dumps(dict(
        batch_size=args.batch_size, workers=args.workers, images=len(frames),
        inference_seconds=inference_seconds, images_per_second=len(frames)/inference_seconds,
        total_seconds=time.monotonic()-started, precision="FP32", deployment_latency=False,
        peak_gpu_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_initialized() else None,
        peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2 if torch.cuda.is_initialized() else None), indent=2) + "\n")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
