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
        object_target = target[..., 0]
        objectness_loss = functional.binary_cross_entropy_with_logits(
            prediction[..., 0],
            object_target,
            pos_weight=self.positive_objectness_weight,
        )
        object_mask = object_target.bool()
        if object_mask.any():
            predicted_xy = prediction[..., 1:3].sigmoid()[object_mask]
            predicted_wh = prediction[..., 3:5].sigmoid()[object_mask]
            xy_loss = functional.smooth_l1_loss(predicted_xy, target[..., 1:3][object_mask])
            wh_loss = functional.smooth_l1_loss(predicted_wh, target[..., 3:5][object_mask])
            box_loss = xy_loss + wh_loss
        else:
            box_loss = prediction[..., 1:5].sum() * 0.0
        return objectness_loss + self.box_weight * box_loss
