"""Three-scale classical SSD baselines, not official SSD300/SSD512 models.

Reuse torchvision's MultiBox head, matching, loss, box coder and NMS. There is
no FPN, extra feature stage, attention, or YOLO component. Inputs are RGB [0,1]
tensors at original resolution; SSD owns normalization, resize and box restore.
"""
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet50, vgg19
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.ssd import SSD

from model_library.vision_training.pretrained import load_model_weights_strict


ARCHITECTURE_REVISION = "classic_ssd3_v1"
MODEL_IDS = ("vgg19_ssd", "resnet50_ssd")


class ThreeScaleBackbone(nn.Module):
    def __init__(self, model_id: str, pretrained_weights: Path | None = None):
        super().__init__()
        self.model_id = model_id
        if model_id == "vgg19_ssd":
            base = vgg19(weights=None)
            if pretrained_weights is not None:
                load_model_weights_strict(base, pretrained_weights)
            # pool3, pool4, pool5: strides 8/16/32, no classifier retained.
            self.stages = nn.ModuleList([
                base.features[:19], base.features[19:28], base.features[28:37],
            ])
            self.out_channels = [256, 512, 512]
        elif model_id == "resnet50_ssd":
            base = resnet50(weights=None)
            if pretrained_weights is not None:
                load_model_weights_strict(base, pretrained_weights)
            self.stages = nn.ModuleList([
                nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool,
                              base.layer1, base.layer2),
                base.layer3, base.layer4,
            ])
            self.out_channels = [512, 1024, 2048]
        else:
            raise ValueError(f"unsupported SSD model_id: {model_id}")

    def forward(self, images):
        features = OrderedDict()
        for name, stage in zip(("c3", "c4", "c5"), self.stages):
            images = stage(images)
            features[name] = images
        return features


class ClassicSSDDetector(nn.Module):
    architecture_revision = ARCHITECTURE_REVISION

    def __init__(self, model_id: str, *, image_size: int = 416,
                 pretrained_weights: Path | None = None,
                 anchor_scales=(0.04, 0.16, 0.40, 0.80),
                 num_foreground_classes: int = 1):
        super().__init__()
        if image_size < 64 or image_size % 32:
            raise ValueError("image_size must be >=64 and divisible by 32")
        if len(anchor_scales) != 4 or not all(0 < s <= 1 for s in anchor_scales):
            raise ValueError("three SSD feature levels require four scales in (0,1]")
        if list(anchor_scales) != sorted(set(anchor_scales)):
            raise ValueError("anchor_scales must be strictly increasing")
        if num_foreground_classes < 1:
            raise ValueError("num_foreground_classes must be positive")
        self.model_id = model_id
        backbone = ThreeScaleBackbone(model_id, pretrained_weights)
        anchors = DefaultBoxGenerator([[2], [2], [2]], scales=list(anchor_scales))
        self.detector = SSD(
            backbone, anchors, (image_size, image_size),
            num_classes=num_foreground_classes + 1,
            image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225],
            score_thresh=0.001, nms_thresh=0.5, detections_per_img=100,
            topk_candidates=1000, iou_thresh=0.5, positive_fraction=0.25,
        )

    def forward(self, images, targets=None):
        return self.detector(images, targets)

    def loss_dict(self, images, targets):
        """Compute SSD loss even in eval mode, without enabling backbone BN updates.

        SSD selects losses using its own training flag. Do not call train() on
        the full model for validation: that would leak validation into BN stats.
        """
        previous = self.detector.training
        self.detector.training = True
        try:
            return self.detector(images, targets)
        finally:
            self.detector.training = previous


def build_from_config(config: dict, *, initialize_backbone: bool = True):
    if config.get("architecture_revision") != ARCHITECTURE_REVISION:
        raise ValueError("SSD architecture revision missing or incompatible")
    if config.get("family") != "classic_ssd" or config.get("model_id") not in MODEL_IDS:
        raise ValueError("expected a VGG19/ResNet50 classic_ssd configuration")
    size = config["input_size"]
    if len(size) != 2 or size[0] != size[1]:
        raise ValueError("this revision requires a square input size")
    weights = None
    if initialize_backbone and config["model"]["imagenet_pretrained"]:
        weights = Path(config["model"]["pretrained_weights"])
        if not weights.is_absolute():
            weights = Path(__file__).resolve().parents[3] / weights
    class_names = config.get("dataset", {}).get("class_names", ["vehicle"])
    if not isinstance(class_names, list) or not all(
        isinstance(name, str) and name for name in class_names
    ):
        raise ValueError("dataset.class_names must be a non-empty list of names")
    return ClassicSSDDetector(
        config["model_id"], image_size=int(size[0]), pretrained_weights=weights,
        anchor_scales=config["detection_head"]["anchor_scales"],
        num_foreground_classes=len(class_names),
    )
