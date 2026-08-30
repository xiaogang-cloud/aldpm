"""Canonical SSD evaluation at original-image coordinates."""
from pathlib import Path

import torch

from model_library.vision_data.ssd_manifest import SSDManifestDataset
from model_library.vision_eval import CocoDetectionEvaluator, ImageRecord
from model_library.vision_eval.detrac import filter_ignored_predictions
from model_library.vision_models.classic_ssd import ARCHITECTURE_REVISION, build_from_config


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


def evaluate(model, manifest, output_dir=None, *, device="cpu", limit=None):
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    dataset = SSDManifestDataset(manifest, training=False)
    evaluator = CocoDetectionEvaluator(max_detections=100)
    model.eval()
    with torch.inference_mode():
        for index in range(len(dataset) if limit is None else min(limit, len(dataset))):
            image, target = dataset[index]
            record = dataset._record(index)
            prediction = model([image.to(device)])[0]
            boxes, scores = filter_ignored_predictions(
                prediction["boxes"].float().cpu().tolist(),
                prediction["scores"].float().cpu().tolist(),
                record["ignored"], ioa_threshold=0.5,
            )
            evaluator.add_image(
                ImageRecord(index + 1, record["width"], record["height"],
                            f"{record['sequence']}/{record['file_name']}"),
                ground_truth_boxes=target["boxes"].tolist(),
                prediction_boxes=boxes, prediction_scores=scores,
            )
    return evaluator.evaluate(output_dir)
