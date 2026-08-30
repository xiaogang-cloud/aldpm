"""Canonical COCO-style detection evaluation backed by pycocotools.

All detector families must convert their outputs to absolute ``xyxy`` boxes in
the original image coordinate system before adding them to this evaluator.
This keeps metric calculation identical across SimpleGrid and YOLO models.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Union


Box = Sequence[float]


@dataclass(frozen=True)
class ImageRecord:
    """Metadata needed by COCOeval for one evaluated image."""

    image_id: int
    width: int
    height: int
    file_name: str


def _xyxy_to_xywh(box: Box, width: int, height: int) -> Optional[list[float]]:
    if len(box) != 4:
        raise ValueError(f"box must contain four coordinates, got {box!r}")
    x1, y1, x2, y2 = (float(value) for value in box)
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width <= 0.0 or box_height <= 0.0:
        return None
    return [x1, y1, box_width, box_height]


class CocoDetectionEvaluator:
    """Collect predictions and compute official COCO bounding-box metrics."""

    def __init__(
        self,
        categories: Optional[Mapping[int, str]] = None,
        *,
        max_detections: int = 100,
    ) -> None:
        if max_detections < 10:
            raise ValueError("max_detections must be at least 10 for COCOeval")
        self.categories = dict(categories or {1: "vehicle"})
        if not self.categories or any(category_id <= 0 for category_id in self.categories):
            raise ValueError("COCO category IDs must be positive integers")
        self.max_detections = max_detections
        self._images: dict[int, dict[str, object]] = {}
        self._ground_truth: list[dict[str, object]] = []
        self._detections: list[dict[str, object]] = []
        self._next_annotation_id = 1

    def add_image(
        self,
        image: ImageRecord,
        *,
        ground_truth_boxes: Iterable[Box],
        prediction_boxes: Iterable[Box],
        prediction_scores: Iterable[float],
        ground_truth_labels: Iterable[int] | None = None,
        prediction_labels: Iterable[int] | None = None,
    ) -> None:
        """Add one image and its original-coordinate targets and predictions."""
        if image.image_id in self._images:
            raise ValueError(f"duplicate image_id: {image.image_id}")
        if image.width <= 0 or image.height <= 0:
            raise ValueError("image dimensions must be positive")

        gt_boxes = list(ground_truth_boxes)
        pred_boxes = list(prediction_boxes)
        pred_scores = [float(score) for score in prediction_scores]
        gt_labels = list(ground_truth_labels or [1] * len(gt_boxes))
        pred_labels = list(prediction_labels or [1] * len(pred_boxes))
        if len(gt_boxes) != len(gt_labels):
            raise ValueError("ground-truth boxes and labels have different lengths")
        if not (len(pred_boxes) == len(pred_scores) == len(pred_labels)):
            raise ValueError("prediction boxes, scores, and labels have different lengths")

        self._images[image.image_id] = {
            "id": image.image_id,
            "width": image.width,
            "height": image.height,
            "file_name": image.file_name,
        }

        for box, label in zip(gt_boxes, gt_labels):
            self._validate_label(label)
            xywh = _xyxy_to_xywh(box, image.width, image.height)
            if xywh is None:
                continue
            self._ground_truth.append(
                {
                    "id": self._next_annotation_id,
                    "image_id": image.image_id,
                    "category_id": int(label),
                    "bbox": xywh,
                    "area": xywh[2] * xywh[3],
                    "iscrowd": 0,
                }
            )
            self._next_annotation_id += 1

        ranked_predictions = sorted(
            zip(pred_boxes, pred_scores, pred_labels),
            key=lambda item: item[1],
            reverse=True,
        )[: self.max_detections]
        for box, score, label in ranked_predictions:
            self._validate_label(label)
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"prediction score must be in [0, 1], got {score}")
            xywh = _xyxy_to_xywh(box, image.width, image.height)
            if xywh is None:
                continue
            self._detections.append(
                {
                    "image_id": image.image_id,
                    "category_id": int(label),
                    "bbox": xywh,
                    "score": score,
                }
            )

    def evaluate(
        self, output_dir: Optional[Union[str, Path]] = None
    ) -> dict[str, Union[float, int]]:
        """Run COCOeval at IoU 0.50:0.95 and optionally save reproducibility files."""
        if not self._images:
            raise RuntimeError("no images were added to the evaluator")
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError as exc:
            raise RuntimeError(
                "pycocotools is required for canonical COCO evaluation; "
                "install requirements-eval.txt"
            ) from exc

        ground_truth = self.ground_truth_dataset()
        coco_gt = COCO()
        coco_gt.dataset = ground_truth
        coco_gt.createIndex()

        coco_dt = COCO()
        coco_dt.dataset = {
            "images": list(self._images.values()),
            "categories": ground_truth["categories"],
            "annotations": [
                {
                    **detection,
                    "id": index,
                    "area": detection["bbox"][2] * detection["bbox"][3],
                    "iscrowd": 0,
                }
                for index, detection in enumerate(self._detections, start=1)
            ],
        }
        coco_dt.createIndex()

        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.params.imgIds = sorted(self._images)
        coco_eval.params.catIds = sorted(self.categories)
        coco_eval.params.maxDets = [1, 10, self.max_detections]
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats
        metrics: dict[str, Union[float, int]] = {
            "AP50_95": float(stats[0]),
            "AP50": float(stats[1]),
            "AP75": float(stats[2]),
            "AP_small": float(stats[3]),
            "AP_medium": float(stats[4]),
            "AP_large": float(stats[5]),
            "AR_max1": float(stats[6]),
            "AR_max10": float(stats[7]),
            f"AR_max{self.max_detections}": float(stats[8]),
            "AR_small": float(stats[9]),
            "AR_medium": float(stats[10]),
            "AR_large": float(stats[11]),
            "images": len(self._images),
            "ground_truth_boxes": len(self._ground_truth),
            "detections": len(self._detections),
        }
        if output_dir is not None:
            self.save_artifacts(output_dir, metrics)
        return metrics

    def ground_truth_dataset(self) -> dict[str, object]:
        return {
            "info": {"description": "ALDPM canonical detection evaluation"},
            "licenses": [],
            "images": list(self._images.values()),
            "annotations": self._ground_truth,
            "categories": [
                {"id": category_id, "name": name, "supercategory": "vehicle"}
                for category_id, name in sorted(self.categories.items())
            ],
        }

    def save_artifacts(
        self,
        output_dir: Union[str, Path],
        metrics: Mapping[str, Union[float, int]],
    ) -> None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        self._write_json(destination / "ground_truth.coco.json", self.ground_truth_dataset())
        self._write_json(destination / "detections.coco.json", self._detections)
        self._write_json(destination / "metrics.json", dict(metrics))

    def _validate_label(self, label: int) -> None:
        if int(label) not in self.categories:
            raise ValueError(f"unknown category ID {label}; expected one of {sorted(self.categories)}")

    @staticmethod
    def _write_json(path: Path, value: object) -> None:
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
