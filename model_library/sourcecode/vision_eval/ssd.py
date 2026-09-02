"""Canonical SSD evaluation at original-image coordinates."""
from pathlib import Path
import time
import json
import threading
import os

import torch

from model_library.vision_data.ssd_manifest import SSDManifestDataset
from model_library.vision_eval import CocoDetectionEvaluator, ImageRecord
from model_library.vision_eval.detrac import filter_ignored_predictions
from model_library.vision_models.classic_ssd import ARCHITECTURE_REVISION, build_from_config
from model_library.vision_eval.batching import ordered_batches


def load_checkpoint(path: Path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture_revision") != ARCHITECTURE_REVISION:
        raise ValueError("not a compatible classic SSD checkpoint; SimpleGrid cannot be resumed")
    config = checkpoint["config"]
    if checkpoint.get("model_id") != config["model_id"]:
        raise ValueError("checkpoint model_id disagrees with its config")
    model = build_from_config(config, initialize_backbone=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


def evaluate(model, manifest, output_dir=None, *, device="cpu", limit=None, batch_size=1, workers=0,
             categories=None):
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    if os.environ.get("ALDPM_STRICT_FP32") == "1":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    dataset = SSDManifestDataset(manifest, training=False)
    evaluator = CocoDetectionEvaluator(categories=categories, max_detections=100)
    model.eval()
    started = time.monotonic()
    total = len(dataset) if limit is None else min(limit, len(dataset))
    thread_data = threading.local()
    def load(index):
        # Manifest datasets seek a file handle; never share that handle between threads.
        if workers:
            if not hasattr(thread_data, "dataset"):
                thread_data.dataset = SSDManifestDataset(manifest, training=False)
            source = thread_data.dataset
        else:
            source = dataset
        image, target = source[index]
        return index, image, target, source._record(index)
    last_progress = 0
    with torch.inference_mode():
        for batch in ordered_batches(range(total), load, batch_size, workers):
            predictions = model([sample[1].to(device) for sample in batch])
            if len(predictions) != len(batch):
                raise ValueError("model output batch length mismatch")
            for (index, image, target, record), prediction in zip(batch, predictions):
                raw_boxes = prediction["boxes"].float().cpu().tolist()
                raw_scores = prediction["scores"].float().cpu().tolist()
                raw_labels = prediction["labels"].long().cpu().tolist()
                ignored = record.get("ignored", [])
                if ignored:
                    boxes, scores, labels = [], [], []
                    for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
                        kept_boxes, kept_scores = filter_ignored_predictions(
                            [box], [score], ignored, ioa_threshold=0.5,
                        )
                        if kept_boxes:
                            boxes.extend(kept_boxes)
                            scores.extend(kept_scores)
                            labels.append(label)
                else:
                    boxes, scores, labels = raw_boxes, raw_scores, raw_labels
                evaluator.add_image(
                    ImageRecord(index + 1, record["width"], record["height"],
                                f"{record['sequence']}/{record['file_name']}"),
                    ground_truth_boxes=target["boxes"].tolist(),
                    prediction_boxes=boxes, prediction_scores=scores,
                    ground_truth_labels=target["labels"].tolist(),
                    prediction_labels=labels,
                )
            completed = batch[-1][0] + 1
            if completed - last_progress >= 500 or completed == total:
                print(f"Inference {completed}/{total}, elapsed={time.monotonic() - started:.1f}s", flush=True)
                last_progress = completed
    inference_seconds = time.monotonic() - started
    metrics = evaluator.evaluate(output_dir)
    if output_dir is not None:
        (Path(output_dir) / "performance.json").write_text(json.dumps(dict(
            batch_size=batch_size, workers=workers, images=total, inference_seconds=inference_seconds,
            images_per_second=total/inference_seconds, total_seconds=time.monotonic()-started,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            precision="FP32", deployment_latency=False), indent=2) + "\n")
    return metrics
