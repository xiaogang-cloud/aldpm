#!/usr/bin/env python3
"""Smoke-test both shared SimpleGrid and Ultralytics data paths."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.data.dataset import YOLODataset

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_library.vision_data import SimpleGridManifestDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--derived-root", type=Path, default=ROOT / "datasets" / "UA-DETRAC" / "derived"
    )
    args = parser.parse_args()
    train_manifest = args.derived_root / "manifests" / "train.jsonl"
    val_manifest = args.derived_root / "manifests" / "val.jsonl"
    train_dataset = SimpleGridManifestDataset(train_manifest, training=True)
    val_dataset = SimpleGridManifestDataset(val_manifest, training=False)
    simple_loader = DataLoader(train_dataset, batch_size=4, num_workers=2, shuffle=False)
    simple_images, simple_targets = next(iter(simple_loader))

    sequence_paths = sorted((args.derived_root / "images" / "train").iterdir())
    yolo_dataset = YOLODataset(
        img_path=str(sequence_paths[0]),
        imgsz=640,
        batch_size=4,
        augment=False,
        hyp=DEFAULT_CFG,
        rect=False,
        cache=False,
        single_cls=True,
        stride=32,
        pad=0.5,
        prefix="smoke: ",
        data={"names": {0: "vehicle"}, "nc": 1, "channels": 3},
        task="detect",
    )
    yolo_sample = yolo_dataset[0]
    result = {
        "simplegrid": {
            "train_images": len(train_dataset),
            "val_images": len(val_dataset),
            "batch_images": list(simple_images.shape),
            "batch_targets": list(simple_targets.shape),
            "positive_cells": int(simple_targets[..., 0].sum()),
        },
        "yolo": {
            "sequence": sequence_paths[0].name,
            "sequence_images": len(yolo_dataset),
            "sample_image": list(yolo_sample["img"].shape),
            "sample_boxes": list(yolo_sample["bboxes"].shape),
            "sample_classes": sorted(set(int(value) for value in yolo_sample["cls"].flatten().tolist())),
        },
        "status": "passed",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
