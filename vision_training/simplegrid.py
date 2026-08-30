"""Numerically stable loss for the single-class SimpleGrid detector."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as functional


class SimpleGridLoss(nn.Module):
    def __init__(
        self,
        *,
        box_weight: float = 5.0,
        positive_objectness_weight: float = 4.0,
    ) -> None:
        super().__init__()
        self.box_weight = box_weight
        self.register_buffer(
            "positive_objectness_weight",
            torch.tensor(float(positive_objectness_weight)),
        )

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if prediction.shape != target.shape or prediction.shape[-1] != 5:
            raise ValueError(
                f"prediction and target must share [B,H,W,5], got "
                f"{tuple(prediction.shape)} and {tuple(target.shape)}"
            )
        # Compute in dense NCHW layout. Besides being the native convolution
        # layout, this avoids non-dense BHWC gradients in MPS conv backward.
        prediction_nchw = prediction.permute(0, 3, 1, 2).contiguous()
        target_nchw = target.permute(0, 3, 1, 2).contiguous()
        object_logits = prediction_nchw[:, 0]
        box_logits = prediction_nchw[:, 1:5]
        object_target = target_nchw[:, 0]
        box_target = target_nchw[:, 1:5]
        objectness_loss = functional.binary_cross_entropy_with_logits(
            object_logits,
            object_target,
            pos_weight=self.positive_objectness_weight,
        )
        object_mask = object_target.unsqueeze(1)
        positive_coordinates = object_mask.sum() * 2.0
        denominator = positive_coordinates.clamp_min(1.0)
        xy_elements = functional.smooth_l1_loss(
            box_logits[:, 0:2].sigmoid(),
            box_target[:, 0:2],
            reduction="none",
        )
        wh_elements = functional.smooth_l1_loss(
            box_logits[:, 2:4].sigmoid(),
            box_target[:, 2:4],
            reduction="none",
        )
        xy_loss = (xy_elements * object_mask).sum() / denominator
        wh_loss = (wh_elements * object_mask).sum() / denominator
        box_loss = xy_loss + wh_loss
        return objectness_loss + self.box_weight * box_loss
