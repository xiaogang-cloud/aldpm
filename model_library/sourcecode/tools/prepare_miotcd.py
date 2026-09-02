#!/usr/bin/env python3
"""Prepare the labeled MIO-TCD train split for two-class detection.

The official test images have no released ground truth and are never used for
checkpoint selection.  This tool deterministically splits the 110,000 labeled
training images, creates hard-linked image views, YOLO labels, and JSONL
manifests shared by the SSD and YOLO trainers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


CLASS_NAMES = ["car", "other_motor_vehicle"]
SOURCE_TO_CLASS = {
    "car": 0,
    "articulated_truck": 1,
    "bus": 1,
    "motorcycle": 1,
    "motorized_vehicle": 1,
    "pickup_truck": 1,
    "single_unit_truck": 1,
    "work_van": 1,
}
EXCLUDED_CLASSES = {"bicycle", "non-motorized_vehicle", "pedestrian"}
EXPECTED_SOURCE_CLASSES = set(SOURCE_TO_CLASS) | EXCLUDED_CLASSES


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_rank(image_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()


def load_annotations(path: Path):
    selected = defaultdict(list)
    excluded = defaultdict(list)
    source_counts = Counter()
    with path.open("r", encoding="utf-8", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), 1):
            if len(row) != 6:
                raise ValueError(f"{path}:{line_number}: expected 6 columns, got {len(row)}")
            image_id, source_class, *coordinates = row
            if source_class not in EXPECTED_SOURCE_CLASSES:
                raise ValueError(f"{path}:{line_number}: unknown class {source_class!r}")
            box = [float(value) for value in coordinates]
            source_counts[source_class] += 1
            if source_class in SOURCE_TO_CLASS:
                selected[image_id].append((SOURCE_TO_CLASS[source_class], box))
            else:
                excluded[image_id].append((source_class, box))
    return selected, excluded, source_counts


def clamp_box(box, width: int, height: int):
    x1, y1, x2, y2 = box
    x1, x2 = min(max(x1, 0.0), width), min(max(x2, 0.0), width)
    y1, y2 = min(max(y1, 0.0), height), min(max(y2, 0.0), height)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def hardlink(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not os.path.samefile(source, destination):
            raise RuntimeError(f"refusing to replace existing image: {destination}")
        return
    os.link(source, destination)


def write_yolo(path: Path, rows, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for class_id, (x1, y1, x2, y2) in rows:
        lines.append(
            f"{class_id} {((x1+x2)/2)/width:.8f} {((y1+y2)/2)/height:.8f} "
            f"{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}"
        )
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between zero and one")

    source = args.source_root.resolve()
    output = args.output_root.resolve()
    image_root = source / "train"
    gt_path = source / "gt_train.csv"
    if not image_root.is_dir() or not gt_path.is_file():
        parser.error("source root must contain train/ and gt_train.csv")
    if output.exists() and any(output.iterdir()):
        parser.error(f"output root is not empty: {output}")

    image_paths = sorted(image_root.glob("*.jpg"))
    if len(image_paths) != 110_000:
        raise RuntimeError(f"expected 110000 labeled train images, found {len(image_paths)}")
    image_ids = [path.stem for path in image_paths]
    if len(set(image_ids)) != len(image_ids):
        raise RuntimeError("duplicate image IDs")
    validation_count = round(len(image_ids) * args.validation_fraction)
    ranked = sorted(image_ids, key=lambda image_id: split_rank(image_id, args.seed))
    validation_ids = set(ranked[:validation_count])

    selected, excluded, source_counts = load_annotations(gt_path)
    annotation_ids = set(selected) | set(excluded)
    missing_images = annotation_ids - set(image_ids)
    if missing_images:
        raise RuntimeError(f"annotations reference {len(missing_images)} missing images")

    manifest_dir = output / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        split: (manifest_dir / f"{split}.jsonl").open("x", encoding="utf-8")
        for split in ("train", "val")
    }
    split_counts = {
        split: {"images": 0, "boxes": [0, 0], "excluded_boxes": 0, "empty_selected_images": 0}
        for split in ("train", "val")
    }
    try:
        for source_path in image_paths:
            image_id = source_path.stem
            split = "val" if image_id in validation_ids else "train"
            with Image.open(source_path) as image:
                width, height = image.size
            selected_rows = []
            for class_id, raw_box in selected.get(image_id, []):
                box = clamp_box(raw_box, width, height)
                if box is not None:
                    selected_rows.append((class_id, box))
            excluded_rows = []
            for source_class, raw_box in excluded.get(image_id, []):
                box = clamp_box(raw_box, width, height)
                if box is not None:
                    excluded_rows.append({"source_class": source_class, "box": box})

            linked_image = output / "images" / split / source_path.name
            label_path = output / "labels" / split / f"{image_id}.txt"
            hardlink(source_path, linked_image)
            write_yolo(label_path, selected_rows, width, height)
            record = {
                "sequence": "MIO-TCD-Localization/train",
                "file_name": source_path.name,
                "image_path": str(linked_image),
                "label_path": str(label_path),
                "width": width,
                "height": height,
                "boxes": [box for _, box in selected_rows],
                "labels": [class_id + 1 for class_id, _ in selected_rows],
                "excluded": excluded_rows,
            }
            handles[split].write(json.dumps(record, separators=(",", ":")) + "\n")
            split_counts[split]["images"] += 1
            split_counts[split]["excluded_boxes"] += len(excluded_rows)
            split_counts[split]["empty_selected_images"] += int(not selected_rows)
            for class_id, _ in selected_rows:
                split_counts[split]["boxes"][class_id] += 1
    finally:
        for handle in handles.values():
            handle.close()

    data_yaml = (
        f"path: {output}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: car\n"
        "  1: other_motor_vehicle\n"
    )
    (output / "miotcd_binary.yaml").write_text(data_yaml, encoding="utf-8")
    summary = {
        "dataset": "MIO-TCD-Localization",
        "license": "CC BY-NC-SA 4.0",
        "official_test_used": False,
        "source_root": str(source),
        "output_root": str(output),
        "gt_train_sha256": sha256(gt_path),
        "split_seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "class_names": CLASS_NAMES,
        "source_to_class": SOURCE_TO_CLASS,
        "excluded_classes": sorted(EXCLUDED_CLASSES),
        "source_annotation_counts": dict(sorted(source_counts.items())),
        "splits": split_counts,
    }
    summary["manifest_sha256"] = {
        split: sha256(manifest_dir / f"{split}.jsonl") for split in ("train", "val")
    }
    (output / "split.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
