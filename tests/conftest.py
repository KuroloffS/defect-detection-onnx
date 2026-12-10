"""One small end-to-end run shared by all tests: synthetic images -> train -> ONNX -> INT8."""

from __future__ import annotations

import pandas as pd
import pytest

from defect.data import make_synthetic_dataset
from defect.export_onnx import export
from defect.quantize import quantize
from defect.train import train

IMAGE_SIZE = 64


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    return make_synthetic_dataset(tmp_path_factory.mktemp("data"), n_good=60, n_defect=30, size=IMAGE_SIZE)


@pytest.fixture(scope="session")
def models_dir(data_root, tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    train(
        data_root,
        out,
        backbone="resnet18",
        image_size=IMAGE_SIZE,
        epochs=2,
        batch_size=16,
        pretrained=False,
        num_workers=0,
    )
    export(out / "model.pt", out / "model.onnx")
    calibration = pd.read_csv(out / "splits.csv").query("split == 'train'")["path"].tolist()[:20]
    quantize(out / "model.onnx", out / "model.int8.onnx", calibration, IMAGE_SIZE)
    return out
