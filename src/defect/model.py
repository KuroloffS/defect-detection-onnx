"""Model creation, the PyTorch dataset, checkpoints and batched prediction."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from defect import CLASS_NAMES
from defect.transforms import augment, preprocess


def create_model(backbone: str = "resnet18", pretrained: bool = True) -> torch.nn.Module:
    """An ImageNet-pretrained backbone with a new 2-class head (transfer learning)."""
    return timm.create_model(backbone, pretrained=pretrained, num_classes=len(CLASS_NAMES))


class DefectDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_size: int, train: bool = False, seed: int = 0):
        self.paths = frame["path"].tolist()
        self.labels = frame["label"].astype(int).tolist()
        self.image_size = image_size
        self.train = train
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = Image.open(self.paths[index])
        if self.train:
            image = augment(image, self.rng)
        return torch.from_numpy(preprocess(image, self.image_size)), self.labels[index]


def save_checkpoint(model: torch.nn.Module, meta: dict, path: str | Path) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: str | Path) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["meta"]
    model = create_model(meta["backbone"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), meta


@torch.no_grad()
def predict_probabilities(
    model: torch.nn.Module,
    frame: pd.DataFrame,
    image_size: int,
    batch_size: int = 64,
    device: str = "cpu",
    num_workers: int = 0,
) -> np.ndarray:
    """Probability of "defect" for every image in the frame."""
    model.eval().to(device)
    loader = DataLoader(DefectDataset(frame, image_size), batch_size=batch_size, num_workers=num_workers)
    chunks = []
    for images, _ in loader:
        logits = model(images.to(device))
        chunks.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(chunks) if chunks else np.array([])
