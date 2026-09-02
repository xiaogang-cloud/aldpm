"""UA-DETRAC annotation parsing and ignored-region handling."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence, Union


@dataclass(frozen=True)
class DetracFrame:
    sequence: str
    frame_number: int
    image_path: Path
    boxes: tuple[tuple[float, float, float, float], ...]
    labels: tuple[int, ...]
    ignored_regions: tuple[tuple[float, float, float, float], ...]


def _box_from_xml(element: ET.Element) -> tuple[float, float, float, float]:
    left = float(element.attrib["left"])
    top = float(element.attrib["top"])
    width = float(element.attrib["width"])
    height = float(element.attrib["height"])
    return left, top, left + width, top + height


def load_detrac_frames(
    images_root: Union[str, Path],
    annotations_root: Union[str, Path],
) -> list[DetracFrame]:
    """Load every annotated frame in deterministic sequence/frame order."""
    image_root = Path(images_root)
    annotation_root = Path(annotations_root)
    frames: list[DetracFrame] = []
    for xml_path in sorted(annotation_root.glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        sequence = root.attrib.get("name") or xml_path.stem
        sequence_dir = image_root / sequence
        ignored_parent = root.find("ignored_region")
        ignored_regions = tuple(
            _box_from_xml(box)
            for box in (() if ignored_parent is None else ignored_parent.findall("box"))
        )
        for frame in sorted(root.findall("frame"), key=lambda item: int(item.attrib["num"])):
            frame_number = int(frame.attrib["num"])
            image_path = _resolve_frame_path(sequence_dir, frame_number)
            target_list = frame.find("target_list")
            boxes = tuple(
                _box_from_xml(box)
                for target in (() if target_list is None else target_list.findall("target"))
                for box in [target.find("box")]
                if box is not None
            )
            frames.append(
                DetracFrame(
                    sequence=sequence,
                    frame_number=frame_number,
                    image_path=image_path,
                    boxes=boxes,
                    labels=tuple(1 for _ in boxes),
                    ignored_regions=ignored_regions,
                )
            )
    if not frames:
        raise RuntimeError(f"no UA-DETRAC frames found under {annotation_root}")
    return frames


def load_detrac_manifest_frames(manifest_path: Union[str, Path]) -> list[DetracFrame]:
    """Load frames from the JSONL manifest produced by ``prepare_detrac.py``."""
    manifest = Path(manifest_path)
    frames: list[DetracFrame] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            file_name = str(record["file_name"])
            digits = re.search(r"(\d+)(?=\.[^.]+$)", file_name)
            frame_number = int(digits.group(1)) if digits else line_number
            frames.append(
                DetracFrame(
                    sequence=str(record["sequence"]),
                    frame_number=frame_number,
                    image_path=Path(record["image_path"]),
                    boxes=tuple(tuple(float(value) for value in box) for box in record["boxes"]),
                    labels=tuple(int(value) for value in record.get("labels", [1] * len(record["boxes"]))),
                    ignored_regions=tuple(
                        tuple(float(value) for value in box) for box in record.get("ignored", [])
                    ),
                )
            )
    if not frames:
        raise RuntimeError(f"no UA-DETRAC frames found in {manifest}")
    return frames


def filter_ignored_predictions(
    boxes: Iterable[Sequence[float]],
    scores: Iterable[float],
    ignored_regions: Iterable[Sequence[float]],
    *,
    ioa_threshold: float = 0.5,
) -> tuple[list[list[float]], list[float]]:
    """Remove detections whose own area is mostly covered by an ignored region."""
    candidate_boxes = list(boxes)
    candidate_scores = list(scores)
    if len(candidate_boxes) != len(candidate_scores):
        raise ValueError("prediction boxes and scores have different lengths")
    regions = list(ignored_regions)
    kept_boxes: list[list[float]] = []
    kept_scores: list[float] = []
    for box, score in zip(candidate_boxes, candidate_scores):
        candidate = [float(value) for value in box]
        if not any(_intersection_over_candidate(candidate, region) >= ioa_threshold for region in regions):
            kept_boxes.append(candidate)
            kept_scores.append(float(score))
    return kept_boxes, kept_scores


def filter_ignored_labeled_predictions(
    boxes: Iterable[Sequence[float]],
    scores: Iterable[float],
    labels: Iterable[int],
    ignored_regions: Iterable[Sequence[float]],
    *,
    ioa_threshold: float = 0.5,
) -> tuple[list[list[float]], list[float], list[int]]:
    """Filter ignored detections while preserving class-label alignment."""
    candidate_boxes = list(boxes)
    candidate_scores = list(scores)
    candidate_labels = list(labels)
    if not (len(candidate_boxes) == len(candidate_scores) == len(candidate_labels)):
        raise ValueError("prediction boxes, scores, and labels have different lengths")
    regions = list(ignored_regions)
    kept_boxes: list[list[float]] = []
    kept_scores: list[float] = []
    kept_labels: list[int] = []
    for box, score, label in zip(candidate_boxes, candidate_scores, candidate_labels):
        candidate = [float(value) for value in box]
        if not any(_intersection_over_candidate(candidate, region) >= ioa_threshold for region in regions):
            kept_boxes.append(candidate)
            kept_scores.append(float(score))
            kept_labels.append(int(label))
    return kept_boxes, kept_scores, kept_labels


def _resolve_frame_path(sequence_dir: Path, frame_number: int) -> Path:
    for suffix in (".jpg", ".jpeg", ".png"):
        candidate = sequence_dir / f"img{frame_number:05d}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"missing image for {sequence_dir.name} frame {frame_number}")


def _intersection_over_candidate(box: Sequence[float], region: Sequence[float]) -> float:
    x1 = max(float(box[0]), float(region[0]))
    y1 = max(float(box[1]), float(region[1]))
    x2 = min(float(box[2]), float(region[2]))
    y2 = min(float(box[3]), float(region[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))
    return intersection / area if area > 0.0 else 0.0
