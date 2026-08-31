"""Prepare the CSV-packaged UA-DETRAC data once for all five experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, BinaryIO, Optional, TextIO, Union

from PIL import Image


def _rank_sequence(sequence: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{sequence}".encode("utf-8")).hexdigest()


def _clamp_box(row: dict[str, str]) -> Optional[list[float]]:
    width = float(row["width"])
    height = float(row["height"])
    x1 = min(max(float(row["xmin"]), 0.0), width)
    y1 = min(max(float(row["ymin"]), 0.0), height)
    x2 = min(max(float(row["xmax"]), 0.0), width)
    y2 = min(max(float(row["ymax"]), 0.0), height)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _load_sequence_annotations(csv_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"width": None, "height": None, "boxes": [], "ignored": []}
    )
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            filename = row["filename"]
            record = records[filename]
            record["width"] = int(float(row["width"]))
            record["height"] = int(float(row["height"]))
            box = _clamp_box(row)
            if box is None:
                continue
            label = row["class"].strip().lower()
            if label == "vehicle":
                record["boxes"].append(box)
            elif label == "ignored":
                record["ignored"].append(box)
    return records


def _safe_sequence_symlink(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    relative_source = Path(os.path.relpath(source, start=destination.parent))
    if destination.is_symlink():
        if destination.readlink() != relative_source:
            raise RuntimeError(f"existing symlink points elsewhere: {destination}")
        return
    if destination.exists():
        raise RuntimeError(f"refusing to replace existing path: {destination}")
    destination.symlink_to(relative_source, target_is_directory=True)


def _write_yolo_label(path: Path, boxes: list[list[float]], width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for x1, y1, x2, y2 in boxes:
        center_x = ((x1 + x2) / 2.0) / width
        center_y = ((y1 + y2) / 2.0) / height
        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height
        lines.append(f"0 {center_x:.8f} {center_y:.8f} {box_width:.8f} {box_height:.8f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def prepare_detrac_dataset(
    source_root: Union[str, Path],
    output_root: Union[str, Path],
    *,
    validation_fraction: float = 0.2,
    seed: int = 20260828,
) -> dict[str, Any]:
    """Create a shared split, JSONL manifests, YOLO labels, and data YAML."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    source = Path(source_root).resolve()
    output = Path(output_root).resolve()
    sequences = sorted(
        path for path in source.iterdir() if path.is_dir() and (path / "annotations.csv").is_file()
    )
    if not sequences:
        raise RuntimeError(f"no sequence directories with annotations.csv found under {source}")

    validation_count = max(1, round(len(sequences) * validation_fraction))
    ranked = sorted(sequences, key=lambda path: _rank_sequence(path.name, seed))
    validation_names = {path.name for path in ranked[:validation_count]}
    split_sequences = {
        "train": [path.name for path in sequences if path.name not in validation_names],
        "val": [path.name for path in sequences if path.name in validation_names],
    }

    manifest_dir = output / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    handles: dict[str, TextIO] = {
        split: (manifest_dir / f"{split}.jsonl").open("w", encoding="utf-8")
        for split in ("train", "val")
    }
    summary: dict[str, Any] = {
        "source_root": str(source),
        "output_root": str(output),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "sequences": split_sequences,
        "splits": {
            "train": {"images": 0, "vehicle_boxes": 0, "ignored_boxes": 0},
            "val": {"images": 0, "vehicle_boxes": 0, "ignored_boxes": 0},
        },
    }
    try:
        for sequence_path in sequences:
            split = "val" if sequence_path.name in validation_names else "train"
            _safe_sequence_symlink(sequence_path, output / "images" / split / sequence_path.name)
            annotations = _load_sequence_annotations(sequence_path / "annotations.csv")
            image_paths = sorted(sequence_path.glob("image*.jpg"))
            for image_path in image_paths:
                record = annotations.get(image_path.name)
                if record is None or record["width"] is None or record["height"] is None:
                    with Image.open(image_path) as image:
                        width, height = image.size
                    boxes: list[list[float]] = []
                    ignored: list[list[float]] = []
                else:
                    width = int(record["width"])
                    height = int(record["height"])
                    boxes = record["boxes"]
                    ignored = record["ignored"]
                label_path = output / "labels" / split / sequence_path.name / f"{image_path.stem}.txt"
                _write_yolo_label(label_path, boxes, width, height)
                manifest_record = {
                    "sequence": sequence_path.name,
                    "file_name": image_path.name,
                    "image_path": str(image_path),
                    "label_path": str(label_path),
                    "width": width,
                    "height": height,
                    "boxes": boxes,
                    "ignored": ignored,
                }
                handles[split].write(json.dumps(manifest_record, separators=(",", ":")) + "\n")
                summary["splits"][split]["images"] += 1
                summary["splits"][split]["vehicle_boxes"] += len(boxes)
                summary["splits"][split]["ignored_boxes"] += len(ignored)
    finally:
        for handle in handles.values():
            handle.close()

    (output / "split.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    data_yaml = (
        f"path: {output}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: vehicle\n"
    )
    (output / "detrac.yaml").write_text(data_yaml, encoding="utf-8")
    return summary


class SimpleGridManifestDataset:
    """Lazy JSONL-backed SimpleGrid dataset safe for multi-worker DataLoader use."""

    def __init__(
        self,
        manifest_path: Union[str, Path],
        *,
        image_size: int = 416,
        grid_size: int = 13,
        training: bool = False,
        horizontal_flip_probability: float = 0.0,
        normalize_imagenet: bool = True,
    ) -> None:
        from torchvision.transforms import ColorJitter

        self.manifest_path = Path(manifest_path)
        self.image_size = image_size
        self.grid_size = grid_size
        self.training = training
        self.horizontal_flip_probability = horizontal_flip_probability
        self.normalize_imagenet = normalize_imagenet
        self.color_jitter = ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)
        self._offsets: list[int] = []
        self._handle: Optional[BinaryIO] = None
        with self.manifest_path.open("rb") as handle:
            while handle.readline():
                self._offsets.append(handle.tell())
        self._offsets.insert(0, 0)
        self._offsets.pop()
        if not self._offsets:
            raise RuntimeError(f"empty manifest: {self.manifest_path}")

    def __len__(self) -> int:
        return len(self._offsets)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        return state

    def _record(self, index: int) -> dict[str, Any]:
        if self._handle is None:
            self._handle = self.manifest_path.open("rb")
        self._handle.seek(self._offsets[index])
        return json.loads(self._handle.readline().decode("utf-8"))

    def __getitem__(self, index: int):
        import torch
        from torchvision.transforms import functional as functional

        record = self._record(index)
        with Image.open(record["image_path"]) as loaded:
            image = loaded.convert("RGB")
        boxes = [list(box) for box in record["boxes"]]
        if self.training and self.horizontal_flip_probability > 0.0:
            if torch.rand(()).item() < self.horizontal_flip_probability:
                image = functional.hflip(image)
                width = float(record["width"])
                boxes = [[width - x2, y1, width - x1, y2] for x1, y1, x2, y2 in boxes]
            image = self.color_jitter(image)
        image = functional.resize(image, [self.image_size, self.image_size], antialias=True)
        image_tensor = functional.to_tensor(image)
        if self.normalize_imagenet:
            image_tensor = functional.normalize(
                image_tensor,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        target = self._encode_target(boxes, int(record["width"]), int(record["height"]))
        return image_tensor, target

    def _encode_target(self, boxes: list[list[float]], width: int, height: int):
        import torch

        target = torch.zeros((self.grid_size, self.grid_size, 5), dtype=torch.float32)
        selected_area = torch.zeros((self.grid_size, self.grid_size), dtype=torch.float32)
        for x1, y1, x2, y2 in boxes:
            box_width = max(0.0, x2 - x1)
            box_height = max(0.0, y2 - y1)
            if box_width <= 0.0 or box_height <= 0.0:
                continue
            center_x = min(max((x1 + x2) / 2.0 / width, 0.0), 1.0 - 1e-7)
            center_y = min(max((y1 + y2) / 2.0 / height, 0.0), 1.0 - 1e-7)
            grid_x = int(center_x * self.grid_size)
            grid_y = int(center_y * self.grid_size)
            area = box_width * box_height
            if area <= selected_area[grid_y, grid_x].item():
                continue
            selected_area[grid_y, grid_x] = area
            target[grid_y, grid_x, 0] = 1.0
            target[grid_y, grid_x, 1] = center_x * self.grid_size - grid_x
            target[grid_y, grid_x, 2] = center_y * self.grid_size - grid_y
            target[grid_y, grid_x, 3] = box_width / width
            target[grid_y, grid_x, 4] = box_height / height
        return target
