"""Find images in the MVTec AD folder layout and split them for supervised training.

MVTec AD layout:  <root>/<category>/train/good/*.png
                  <root>/<category>/test/good/*.png
                  <root>/<category>/test/<defect_type>/*.png    (masks live in ground_truth/, ignored)

MVTec AD is built for anomaly detection (train on good images only). Here all images are
pooled and re-split into good vs defect for a supervised classifier; say so in the README.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
from sklearn.model_selection import train_test_split

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def scan_mvtec(root: str | Path, categories: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for category_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        if categories and category_dir.name not in categories:
            continue
        for split in ("train", "test"):
            split_dir = category_dir / split
            if not split_dir.is_dir():
                continue
            for kind_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
                for image in sorted(kind_dir.iterdir()):
                    if image.suffix.lower() in IMAGE_SUFFIXES:
                        rows.append(
                            {
                                "path": str(image),
                                "label": 0 if kind_dir.name == "good" else 1,
                                "category": category_dir.name,
                                "defect_type": kind_dir.name,
                            }
                        )
    if not rows:
        raise FileNotFoundError(f"No images found under {root} (expected <category>/train|test/<type>/*.png)")
    return pd.DataFrame(rows)


def split_dataset(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42):
    """Stratified by category AND label, so every split has defects of every category."""
    strata = df["category"] + "/" + df["label"].astype(str)
    train_val, test = train_test_split(df, test_size=test_frac, stratify=strata, random_state=seed)
    strata_tv = train_val["category"] + "/" + train_val["label"].astype(str)
    train, val = train_test_split(
        train_val, test_size=val_frac / (1 - test_frac), stratify=strata_tv, random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def make_synthetic_dataset(
    root: str | Path, n_good: int = 80, n_defect: int = 40, size: int = 96, seed: int = 0
) -> Path:
    """A tiny MVTec-shaped dataset (textured surfaces, some with scratches or spots).

    Used by the tests and CI, and handy to try the pipeline before downloading MVTec AD.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    root = Path(root)

    def surface() -> Image.Image:
        base = np_rng.normal(150, 12, (size, size)) + 12 * np.sin(np.arange(size) / rng.uniform(2, 5))[None, :]
        return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGB").filter(ImageFilter.SMOOTH)

    def with_defect(image: Image.Image, kind: str) -> Image.Image:
        draw = ImageDraw.Draw(image)
        if kind == "scratch":
            x0, y0 = rng.randint(5, size // 2), rng.randint(5, size - 5)
            draw.line(
                [(x0, y0), (x0 + rng.randint(size // 3, size // 2), y0 + rng.randint(-20, 20))],
                fill=(40, 40, 40),
                width=rng.randint(2, 4),
            )
        else:
            x, y, r = rng.randint(10, size - 10), rng.randint(10, size - 10), rng.randint(4, 8)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(235, 220, 90))
        return image

    for i in range(n_good):
        split = "train" if i < n_good * 0.7 else "test"
        path = root / "synthetic" / split / "good" / f"{i:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        surface().save(path)
    for i in range(n_defect):
        kind = "scratch" if i % 2 == 0 else "spot"
        path = root / "synthetic" / "test" / kind / f"{i:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        with_defect(surface(), kind).save(path)
    return root
