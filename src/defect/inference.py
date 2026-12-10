"""ONNX Runtime classifier used by the API and the demo. Needs only numpy, Pillow and onnxruntime."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from defect.transforms import preprocess


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class OnnxDefectClassifier:
    def __init__(self, model_path: str | Path, metadata_path: str | Path, threads: int | None = None):
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.model_path = Path(model_path)
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        meta = json.loads(Path(metadata_path).read_text())
        self.image_size = meta["image_size"]
        self.threshold = float(meta["threshold"])
        self.class_names = meta["class_names"]

    def probabilities(self, batch: np.ndarray) -> np.ndarray:
        logits = self.session.run(None, {self.input_name: batch.astype(np.float32)})[0]
        return softmax(logits)[:, 1]

    def predict(self, image: Image.Image) -> dict:
        started = time.perf_counter()
        probability = float(self.probabilities(preprocess(image, self.image_size)[None])[0])
        return {
            "label": self.class_names[int(probability >= self.threshold)],
            "defect_probability": round(probability, 4),
            "threshold": round(self.threshold, 4),
            "model": self.model_path.name,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
