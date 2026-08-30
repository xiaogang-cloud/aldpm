from __future__ import annotations

import json

import pytest

from model_library.vision_eval.coco_detection import CocoDetectionEvaluator, ImageRecord
from model_library.vision_eval.detrac import filter_ignored_predictions, load_detrac_manifest_frames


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


def test_loads_csv_derived_jsonl_manifest(tmp_path):
    image = tmp_path / "image000123.jpg"
    image.touch()
    manifest = tmp_path / "val.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "sequence": "MVI_1",
                "file_name": image.name,
                "image_path": str(image),
                "boxes": [[1, 2, 11, 12]],
                "ignored": [[20, 21, 30, 31]],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    frames = load_detrac_manifest_frames(manifest)
    assert len(frames) == 1
    assert frames[0].frame_number == 123
    assert frames[0].boxes == ((1.0, 2.0, 11.0, 12.0),)
    assert frames[0].ignored_regions == ((20.0, 21.0, 30.0, 31.0),)
