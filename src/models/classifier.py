"""ConvNeXt-Tiny crop classifier: data, augmentation, model.

Data     : data/processed/crops/<split>/<class>/*.jpg, listed in data/processed/crops.csv
Augment  : applied to the TRAIN split only (see train_transform). Colour changes are mild on
           purpose: faded or dirty paint is what separates the classes.
Model    : torchvision ConvNeXt-Tiny with a new 2-class head (ImageNet weights when pretrained).
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transform(size: int, aug: dict) -> transforms.Compose:
    """Training-only augmentation."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(float(aug["scale_min"]), 1.0), ratio=tuple(aug["ratio"])),
        transforms.RandomHorizontalFlip(float(aug["hflip"])),
        transforms.RandomRotation(float(aug["rotation_deg"])),
        transforms.ColorJitter(brightness=float(aug["brightness"]), contrast=float(aug["contrast"]),
                               saturation=float(aug["saturation"])),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size: int) -> transforms.Compose:
    """Validation, test and serving: no randomness."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class CropDataset(Dataset):
    """The crops of one split, as (image tensor, class id)."""

    def __init__(self, crops_csv: Path, crops_root: Path, split: str, transform, class_ids: dict[str, int]):
        with open(crops_csv, newline="", encoding="utf-8-sig") as fh:
            rows = [r for r in csv.DictReader(fh) if r["split"] == split]
        self.items = [(crops_root / r["file"], class_ids[r["label"]]) for r in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, class_id = self.items[index]
        with Image.open(path) as im:
            image = im.convert("RGB")
        return self.transform(image), class_id

    @property
    def labels(self) -> list[int]:
        return [c for _, c in self.items]


def class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights (a class with half the examples gets twice the weight)."""
    counts = Counter(labels)
    total = sum(counts.values())
    return torch.tensor([total / (num_classes * max(counts.get(c, 0), 1)) for c in range(num_classes)],
                        dtype=torch.float32)


def build_convnext_tiny(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """ConvNeXt-Tiny with the last linear layer replaced by a fresh num_classes head."""
    weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.convnext_tiny(weights=weights)
    last = model.classifier[2]
    model.classifier[2] = nn.Linear(last.in_features, num_classes)
    nn.init.normal_(model.classifier[2].weight, std=0.02)
    nn.init.zeros_(model.classifier[2].bias)
    return model
