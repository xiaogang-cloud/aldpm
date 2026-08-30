"""SimpleGrid output decoding for the shared COCO evaluator."""

from __future__ import annotations

from typing import Any

import torch
from torchvision.ops import nms


def decode_simplegrid(
    output: torch.Tensor,
    *,
    original_width: int,
    original_height: int,
    score_threshold: float = 0.001,
    nms_iou_threshold: float = 0.5,
    max_detections: int = 100,
) -> tuple[list[list[float]], list[float]]:
    """Decode one ``[H,W,5]`` tensor into original-image ``xyxy`` boxes."""
    if output.ndim != 3 or output.shape[-1] != 5:
        raise ValueError(f"expected [H,W,5] SimpleGrid output, got {tuple(output.shape)}")
    grid_height, grid_width = output.shape[:2]
    scores = output[..., 0].sigmoid()
    cells = (scores >= score_threshold).nonzero(as_tuple=False)
    if cells.numel() == 0:
        return [], []

    rows, columns = cells[:, 0], cells[:, 1]
    selected = output[rows, columns]
    center_x = (columns.float() + selected[:, 1].sigmoid()) / grid_width * original_width
    center_y = (rows.float() + selected[:, 2].sigmoid()) / grid_height * original_height
    width = selected[:, 3].sigmoid() * original_width
    height = selected[:, 4].sigmoid() * original_height
    boxes = torch.stack(
        (center_x - width / 2, center_y - height / 2, center_x + width / 2, center_y + height / 2),
        dim=1,
    )
    selected_scores = scores[rows, columns]
    keep = nms(boxes, selected_scores, nms_iou_threshold)[:max_detections]
    boxes = boxes[keep].detach().cpu()
    selected_scores = selected_scores[keep].detach().cpu()
    return boxes.tolist(), selected_scores.tolist()


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Extract a state dict without accepting serialized executable model objects."""
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must be a state_dict or a dictionary containing one")
    for key in ("state_dict", "model_state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            checkpoint = value
            break
    if not checkpoint or not all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        raise TypeError("checkpoint does not contain a tensor state_dict")
    return {
        (key.removeprefix("module.")): value
        for key, value in checkpoint.items()
    }
