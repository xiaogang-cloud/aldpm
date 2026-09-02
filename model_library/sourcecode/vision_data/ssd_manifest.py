"""Variable-length boxes for SSD; never collapse objects onto a grid."""
import torch
from PIL import Image
from torchvision.transforms import functional as F

from .detrac_csv import SimpleGridManifestDataset


class SSDManifestDataset(SimpleGridManifestDataset):
    def __getitem__(self, index):
        record = self._record(index)
        with Image.open(record["image_path"]) as loaded:
            image = loaded.convert("RGB")
        width, height = image.size
        if (width, height) != (record["width"], record["height"]):
            raise ValueError(f"manifest/image dimensions differ: {record['image_path']}")
        boxes = torch.tensor(record["boxes"], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(
            record.get("labels", [1] * len(boxes)), dtype=torch.int64
        ).reshape(-1)
        if len(labels) != len(boxes):
            raise ValueError("manifest labels/boxes length mismatch")
        if len(labels) and int(labels.min()) < 1:
            raise ValueError("SSD foreground labels must start at 1; 0 is background")
        if not torch.isfinite(boxes).all():
            raise ValueError("non-finite ground-truth box")
        if boxes.numel():
            boxes[:, 0::2].clamp_(0, width)
            boxes[:, 1::2].clamp_(0, height)
            if not ((boxes[:, 2:] - boxes[:, :2]) > 0).all():
                raise ValueError("degenerate ground-truth box")
        if self.training:
            if torch.rand(()).item() < self.horizontal_flip_probability:
                image = F.hflip(image)
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
            image = self.color_jitter(image)
        return F.to_tensor(image), {
            "boxes": boxes,
            "labels": labels,
        }


def detection_collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
