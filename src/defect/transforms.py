"""Image preprocessing in plain NumPy + Pillow.

Training, evaluation, the ONNX benchmark and the API all call `preprocess`, so a served
image is prepared exactly like a training image. The API does not need PyTorch at all.
"""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageEnhance

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image: Image.Image, size: int) -> np.ndarray:
    """PIL image -> float32 array of shape (3, size, size), ImageNet-normalised."""
    image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(array.transpose(2, 0, 1))


def augment(image: Image.Image, rng: random.Random) -> Image.Image:
    """Label-preserving changes: a scratch is still a scratch when flipped or rotated."""
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    image = image.rotate(rng.choice([0, 90, 180, 270]))
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.15))
    return ImageEnhance.Contrast(image).enhance(rng.uniform(0.85, 1.15))
