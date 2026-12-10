import json

import numpy as np
import torch
from PIL import Image

from defect.benchmark import benchmark
from defect.export_onnx import export
from defect.gradcam import grad_cam, overlay
from defect.inference import OnnxDefectClassifier
from defect.model import load_checkpoint

from .conftest import IMAGE_SIZE


def test_training_writes_checkpoint_and_metadata(models_dir):
    meta = json.loads((models_dir / "model.json").read_text())
    assert meta["image_size"] == IMAGE_SIZE and 0 <= meta["threshold"] <= 1
    assert {"f1", "defect_recall", "confusion"} <= set(meta["test_metrics"])
    model, loaded_meta = load_checkpoint(models_dir / "model.pt")
    assert loaded_meta["backbone"] == "resnet18"
    assert model(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)).shape == (1, 2)


def test_onnx_matches_pytorch(models_dir, tmp_path):
    _, max_diff = export(models_dir / "model.pt", tmp_path / "check.onnx")
    assert max_diff < 1e-3


def test_int8_model_is_smaller_and_agrees(models_dir, data_root):
    fp32 = OnnxDefectClassifier(models_dir / "model.onnx", models_dir / "model.json")
    int8 = OnnxDefectClassifier(models_dir / "model.int8.onnx", models_dir / "model.json")
    assert (models_dir / "model.int8.onnx").stat().st_size < 0.5 * (models_dir / "model.onnx").stat().st_size
    image = Image.open(next(data_root.rglob("*.png")))
    result = int8.predict(image)
    assert result["label"] in ("good", "defect") and 0 <= result["defect_probability"] <= 1
    assert abs(fp32.predict(image)["defect_probability"] - result["defect_probability"]) < 0.2


def test_benchmark_compares_three_variants(models_dir, tmp_path):
    rows = benchmark(models_dir, tmp_path, threads=2, runs=10)
    assert [r["variant"] for r in rows] == ["PyTorch FP32", "ONNX FP32", "ONNX INT8"]
    assert rows[2]["size_mb"] < rows[1]["size_mb"]
    assert (tmp_path / "benchmark.md").read_text().count("|") > 20


def test_grad_cam_heatmap(models_dir, data_root):
    model, meta = load_checkpoint(models_dir / "model.pt")
    image = Image.open(next(data_root.rglob("scratch/*.png")))
    cam = grad_cam(model, image, meta["image_size"])
    assert cam.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert np.isclose(cam.min(), 0) and cam.max() <= 1.0 + 1e-6
    assert overlay(image, cam).size == (IMAGE_SIZE, IMAGE_SIZE)
