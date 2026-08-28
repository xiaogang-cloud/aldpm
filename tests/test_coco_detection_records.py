from __future__ import annotations

import pytest

from vision_eval.coco_detection import CocoDetectionEvaluator, ImageRecord
from vision_eval.detrac import filter_ignored_predictions


def test_records_original_coordinate_boxes_and_clamps_boundaries():
    evaluator = CocoDetectionEvaluator(max_detections=100)
    evaluator.add_image(
        ImageRecord(1, 100, 80, "sequence/img00001.jpg"),
        ground_truth_boxes=[[-2, 5, 20, 30]],
        prediction_boxes=[[10, 10, 120, 90]],
        prediction_scores=[0.9],
    )
    dataset = evaluator.ground_truth_dataset()
    assert dataset["annotations"][0]["bbox"] == [0.0, 5.0, 20.0, 25.0]


def test_rejects_duplicate_image_ids():
    evaluator = CocoDetectionEvaluator(max_detections=100)
    image = ImageRecord(1, 100, 80, "one.jpg")
    evaluator.add_image(
        image,
        ground_truth_boxes=[],
        prediction_boxes=[],
        prediction_scores=[],
    )
    with pytest.raises(ValueError, match="duplicate image_id"):
        evaluator.add_image(
            image,
            ground_truth_boxes=[],
            prediction_boxes=[],
            prediction_scores=[],
        )


def test_filters_predictions_mostly_inside_detrac_ignored_regions():
    boxes, scores = filter_ignored_predictions(
        [[0, 0, 10, 10], [20, 20, 30, 30]],
        [0.9, 0.8],
        [[0, 0, 8, 10]],
        ioa_threshold=0.5,
    )
    assert boxes == [[20.0, 20.0, 30.0, 30.0]]
    assert scores == [0.8]
